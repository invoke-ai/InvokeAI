"""CPU-only tests for the qualified NVFP4 scaled_mm adapter selection."""

import pytest
import torch
import torch.nn.functional as functional

from invokeai.backend.quantization import nvfp4_capability as caps
from invokeai.backend.quantization import nvfp4_matmul as matmul

_fast_dispatch_build_family_cache = caps._fast_dispatch_build_family
_scaled_mm_v2_recipe_values_cache = caps._scaled_mm_v2_recipe_values


pytestmark = pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2")
    or not hasattr(torch, "float8_e4m3fn")
    or not hasattr(functional, "ScalingType")
    or not hasattr(functional, "SwizzleType"),
    reason="torch packed FP4/FP8 view dtypes are unavailable",
)


@pytest.fixture(autouse=True)
def clear_dispatch_caches():
    _fast_dispatch_build_family_cache.cache_clear()
    _scaled_mm_v2_recipe_values_cache.cache_clear()
    yield
    _fast_dispatch_build_family_cache.cache_clear()
    _scaled_mm_v2_recipe_values_cache.cache_clear()


def _operands():
    return (
        torch.zeros((4, 8), dtype=torch.uint8),
        torch.zeros((4, 8), dtype=torch.uint8),
        torch.tensor(1.0),
        torch.zeros((8, 16), dtype=torch.uint8),
        torch.zeros((8, 1), dtype=torch.uint8),
        torch.tensor(1.0),
        None,
        torch.bfloat16,
    )


def test_qualified_stock_adapter_uses_preconverted_v2_recipe(monkeypatch):
    expected = torch.tensor([5.0])
    raw_calls = []

    def raw(*args):
        raw_calls.append(args)
        return expected

    if caps._STOCK_SCALED_MM is None:
        pytest.skip("installed torch functional.scaled_mm is not the stock v2 adapter")
    monkeypatch.setattr(caps, "_fast_dispatch_build_family", lambda: True)
    monkeypatch.setattr(torch, "_scaled_mm_v2", raw, raising=False)

    result = matmul._scaled_mm(*_operands())

    assert result is expected
    assert len(raw_calls) == 1
    args = raw_calls[0]
    assert args[3] == [functional.ScalingType.BlockWise1x16.value, functional.ScalingType.TensorWise.value]
    assert args[4] == [functional.SwizzleType.SWIZZLE_32_4_4.value, functional.SwizzleType.NO_SWIZZLE.value]
    assert args[6:8] == args[3:5]
    assert args[9:] == (torch.bfloat16, (), False)


def test_patched_functional_adapter_uses_public_path(monkeypatch):
    expected = torch.tensor([9.0])
    public_calls = []
    raw_calls = []

    def public(*args, **kwargs):
        public_calls.append((args, kwargs))
        return expected

    def raw(*args):
        raw_calls.append(args)
        return torch.zeros_like(expected)

    monkeypatch.setattr(caps, "_fast_dispatch_build_family", lambda: True)
    monkeypatch.setattr(functional, "scaled_mm", public)
    monkeypatch.setattr(torch, "_scaled_mm_v2", raw, raising=False)

    result = matmul._scaled_mm(*_operands())

    assert result is expected
    assert len(public_calls) == 1
    assert not raw_calls


def test_unqualified_build_uses_public_path_even_with_raw_operator(monkeypatch):
    expected = torch.tensor([11.0])
    public_calls = []
    raw_calls = []

    def public(*args, **kwargs):
        public_calls.append((args, kwargs))
        return expected

    def raw(*args):
        raw_calls.append(args)
        return torch.zeros_like(expected)

    monkeypatch.setattr(caps, "_fast_dispatch_build_family", lambda: False)
    monkeypatch.setattr(functional, "scaled_mm", public)
    monkeypatch.setattr(torch, "_scaled_mm_v2", raw, raising=False)

    result = matmul._scaled_mm(*_operands())

    assert result is expected
    assert len(public_calls) == 1
    assert not raw_calls


def test_raw_api_absence_uses_public_path(monkeypatch):
    expected = torch.tensor([13.0])
    public_calls = []

    def public(*args, **kwargs):
        public_calls.append((args, kwargs))
        return expected

    monkeypatch.setattr(caps, "_fast_dispatch_build_family", lambda: True)
    monkeypatch.setattr(functional, "scaled_mm", public)
    monkeypatch.delattr(torch, "_scaled_mm_v2", raising=False)
    monkeypatch.setattr(caps, "_scaled_mm_v2_recipe", lambda: ([2, 0], [1, 0]))

    result = matmul._scaled_mm(*_operands())

    assert result is expected
    assert len(public_calls) == 1
