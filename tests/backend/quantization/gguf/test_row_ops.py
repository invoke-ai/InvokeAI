import gguf
import pytest
import torch

from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.gguf.row_ops import chunk_rows, take_rows
from tests.fixtures.quantized_payloads import fused_ggml

_Q8_0 = gguf.GGMLQuantizationType.Q8_0


def _q8_0(rows: int, cols: int) -> tuple[GGMLTensor, torch.Tensor]:
    values = torch.randn(rows, cols, generator=torch.Generator().manual_seed(0))
    packed = torch.from_numpy(gguf.quantize(values.numpy(), _Q8_0))
    tensor = GGMLTensor(packed, _Q8_0, torch.Size((rows, cols)), torch.float32)
    return tensor, tensor.get_dequantized_tensor()


def test_rows_of_a_packed_tensor_are_gathered_without_unpacking() -> None:
    """A subset in a new order, so the result's shape has to follow the index, not the source."""
    tensor, dequantized = _q8_0(6, 64)
    index = torch.tensor([4, 0, 5])

    rows = take_rows(tensor, index)

    assert isinstance(rows, GGMLTensor)
    assert rows._ggml_quantization_type is _Q8_0
    assert rows.compute_dtype is torch.float32
    assert rows.shape == (3, 64)
    assert torch.equal(rows.get_dequantized_tensor(), dequantized[index])


def test_packed_data_not_stored_one_row_per_output_is_refused() -> None:
    """ComfyUI-GGUF reshapes tensors its quantizer rejects and records the native shape; such packed
    rows are not output rows, and gathering them would mix values across outputs."""
    tensor, _ = _q8_0(6, 64)
    reshaped = GGMLTensor(tensor.quantized_data.reshape(3, -1), _Q8_0, tensor.tensor_shape, torch.float32)

    with pytest.raises(ValueError, match="not stored one row per output"):
        take_rows(reshaped, torch.tensor([0, 1]))


@pytest.mark.parametrize(
    "qtype", [gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_K], ids=lambda t: t.name
)
def test_chunks_are_exactly_their_rows_and_stay_packed(qtype) -> None:
    fused = fused_ggml(qtype)

    parts = chunk_rows(fused, 3)

    for part, third in zip(parts, fused.get_dequantized_tensor().chunk(3), strict=True):
        assert isinstance(part, GGMLTensor) and part._ggml_quantization_type is qtype
        assert torch.equal(part.get_dequantized_tensor(), third)


def test_each_chunk_owns_storage_the_size_of_its_rows() -> None:
    fused = fused_ggml(gguf.GGMLQuantizationType.Q8_0)

    parts = chunk_rows(fused, 3)

    storages = {part.quantized_data.untyped_storage().data_ptr() for part in parts}
    assert len(storages) == 3
    for part in parts:
        assert part.quantized_data.untyped_storage().nbytes() == part.quantized_data.nbytes
