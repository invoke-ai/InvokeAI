"""Cutting an SDNQTensor into row parts, or joining parts by rows, keeps it packed and changes no value."""

import sys

import pytest
import torch

from invokeai.backend.quantization.sdnq.row_ops import can_cat_rows, cat_rows, cat_rows_nbytes, chunk_rows
from invokeai.backend.quantization.sdnq.utils import SDNQQuantizationType
from tests.fixtures.quantized_payloads import fused_sdnq, unique_storage_bytes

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


def _parts(kind: str, *, svd: bool = False, dtype: torch.dtype = torch.float32) -> list:
    """Separately exported projections of 2, 4 and 6 rows, with corrections of rank 1, 2 and 3 when ``svd``."""
    parts = []
    for index, chunks in enumerate((6, 3, 2)):
        piece = chunk_rows(fused_sdnq(kind, svd=svd), chunks)[0]
        piece.compute_dtype = dtype
        # Different values per part, so that a mixed-up part cannot pass.
        piece._scale = piece._scale * (index + 1)
        if svd:
            piece._svd_up = piece._svd_up[:, : index + 1] + index
            piece._svd_down = piece._svd_down[: index + 1] - index
        parts.append(piece)
    return parts


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("svd", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_joined_parts_stay_packed_and_dequantize_bit_identically(kind: str, svd: bool, dtype: torch.dtype) -> None:
    if svd and dtype is torch.bfloat16 and sys.platform == "win32":
        pytest.skip("CPU bf16 matmul faults on part of the hosted Windows fleet")
    parts = _parts(kind, svd=svd, dtype=dtype)
    expected = torch.cat([p.get_dequantized_tensor() for p in parts])

    assert can_cat_rows(parts)
    joined = cat_rows(parts)

    assert joined.shape == expected.shape
    assert torch.equal(joined.get_dequantized_tensor(), expected)
    # Copies and device moves rebuild the wrapper.
    assert torch.equal(joined.clone().get_dequantized_tensor(), expected)
    assert unique_storage_bytes([joined]) == joined.sdnq_storage_nbytes() == cat_rows_nbytes(parts)


def test_a_device_move_takes_every_part_along() -> None:
    joined = cat_rows(_parts("uint4_2d", svd=True))

    moved = joined.to("meta")

    assert {t.device.type for t in moved.storage_tensors()} == {"meta"}
    assert moved.sdnq_storage_nbytes() == joined.sdnq_storage_nbytes()
    assert moved._svd_blocks == joined._svd_blocks == ((2, 1), (4, 2), (6, 3))


def test_a_part_without_correction_is_left_as_it_is() -> None:
    parts = _parts("uint4_2d", svd=True)
    parts[1]._svd_up = parts[1]._svd_down = None
    expected = torch.cat([p.get_dequantized_tensor() for p in parts])

    assert torch.equal(cat_rows(parts).get_dequantized_tensor(), expected)


def test_a_joined_tensor_is_not_cut_again() -> None:
    with pytest.raises(ValueError, match="fused from parts"):
        chunk_rows(cat_rows(_parts("uint4_2d", svd=True)), 3)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: setattr(p, "_group_size", 16),
        lambda p: setattr(p, "compute_dtype", torch.bfloat16),
        lambda p: setattr(p, "_zero_point", None),
        lambda p: setattr(p, "_scale", p._scale.half()),
        lambda p: setattr(p, "_scale", p._scale[:, :1]),
        lambda p: setattr(p, "quantized_data", p.quantized_data.reshape(-1)),
        lambda p: setattr(p, "quantized_data", p.quantized_data[:-1]),
        lambda p: setattr(p, "_quantization_type", SDNQQuantizationType.INT5_ASYM),
        lambda p: setattr(p, "quantized_data", p.quantized_data.to(torch.int8)),
        lambda p: setattr(p, "_svd_blocks", ((4, 2),)),
        lambda p: setattr(p, "_svd_up", p._svd_up.half()),
    ],
    ids=[
        "group size",
        "compute dtype",
        "no zero point",
        "scale dtype",
        "scale groups",
        "storage layout",
        "short data",
        "quantization type",
        "data dtype",
        "already joined",
        "svd dtype",
    ],
)
def test_parts_that_differ_are_not_joined(change) -> None:
    parts = _parts("uint4_2d", svd=True)
    assert can_cat_rows(parts)
    change(parts[1])

    assert not can_cat_rows(parts)
    with pytest.raises(ValueError, match="without unpacking"):
        cat_rows(parts)


def test_flat_int8_is_not_joined() -> None:
    parts = _parts("int8_sym_tensor")
    for part in parts:
        part.quantized_data = part.quantized_data.reshape(-1)

    # Each part decodes with its one scale. A scale per row would not broadcast against flat data.
    assert all(p.get_dequantized_tensor().shape == p.tensor_shape for p in parts)
    assert not can_cat_rows(parts)


def test_other_quantization_or_plain_weights_are_not_joined() -> None:
    packed = _parts("uint4_2d")

    assert not can_cat_rows([packed[0], _parts("int5")[0]])
    assert not can_cat_rows([packed[0], packed[1].get_dequantized_tensor()])
    assert not can_cat_rows([])
