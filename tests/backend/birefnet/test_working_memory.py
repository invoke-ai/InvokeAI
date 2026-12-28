"""The BiRefNet working-memory estimate."""

import pytest
import torch

from invokeai.backend.birefnet.checkpoint import build_birefnet
from invokeai.backend.birefnet.working_memory import estimate_birefnet_working_memory
from invokeai.backend.util.calc_tensor_size import largest_module_bytes
from tests.backend.birefnet.checkpoint_fixtures import TINY

CPU = torch.device("cpu")


def _estimate(model: torch.nn.Module, side: int, dtype: torch.dtype) -> int:
    return estimate_birefnet_working_memory(model, height=side, width=side, device=CPU, dtype=dtype).reservation_bytes


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_every_dtype_the_loader_builds_has_a_line_that_grows_with_the_input(dtype: torch.dtype) -> None:
    model = build_birefnet(TINY)

    assert 0 < _estimate(model, 1024, dtype) < _estimate(model, 2048, dtype)


def test_the_estimate_prices_the_largest_layer_partial_loading_streams() -> None:
    model = build_birefnet(TINY)
    estimate = estimate_birefnet_working_memory(model, height=64, width=64, device=CPU, dtype=torch.float32)

    streamed = next(term for term in estimate.terms if term.name == "streamed_layer")

    assert streamed.included and streamed.bytes == largest_module_bytes(model) > 0


def test_a_dtype_the_loader_never_builds_is_refused() -> None:
    with pytest.raises(ValueError, match="no torch.float64 line"):
        _estimate(build_birefnet(TINY), 64, torch.float64)


def test_bfloat16_has_no_line_because_the_loader_never_builds_it() -> None:
    with pytest.raises(ValueError, match="no torch.bfloat16 line"):
        _estimate(build_birefnet(TINY), 64, torch.bfloat16)
