import pytest
import torch

from invokeai.backend.quantization.dense_decode import (
    FINITE_CHECK_FLOAT8_MAX_ELEMENTS,
    FINITE_CHECK_MAX_ELEMENTS,
    finite_check_scratch_bytes,
    require_finite_dense_weight,
)


@pytest.mark.parametrize("layout", ["wide-row", "transposed", "strided"])
def test_finite_validation_covers_large_nonfinite_views_with_bounded_copies(layout: str, monkeypatch) -> None:
    if layout == "wide-row":
        weight = torch.ones((1, (1 << 20) + 1), dtype=torch.bfloat16)
    elif layout == "transposed":
        weight = torch.ones((2, (1 << 19) + 1), dtype=torch.bfloat16).t()
    else:
        weight = torch.ones((2, 2 * ((1 << 19) + 1)), dtype=torch.bfloat16)[:, ::2]
    weight[-1, -1] = float("nan")
    real_aminmax = torch.aminmax
    inspected: list[torch.Tensor] = []

    def inspect_slab(slab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inspected.append(slab)
        return real_aminmax(slab)

    monkeypatch.setattr(torch, "aminmax", inspect_slab)

    with pytest.raises(ValueError, match="does not decode to finite dense values"):
        require_finite_dense_weight(weight, architecture="test", path="linear", source="fp8", dtype=weight.dtype)

    assert sum(slab.numel() for slab in inspected) == weight.numel()
    assert max(slab.numel() for slab in inspected) <= FINITE_CHECK_MAX_ELEMENTS
    if layout == "wide-row":
        assert max(slab.numel() for slab in inspected) == FINITE_CHECK_MAX_ELEMENTS


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_finite_validation_accepts_supported_dense_float_dtypes(dtype: torch.dtype) -> None:
    require_finite_dense_weight(
        torch.ones((2, 3, 4), dtype=dtype), architecture="test", path="linear", source="int8", dtype=dtype
    )


def test_float8_finite_validation_uses_a_bounded_float32_fallback(monkeypatch) -> None:
    weight = torch.ones((1, FINITE_CHECK_FLOAT8_MAX_ELEMENTS + 1), dtype=torch.float8_e4m3fn)
    weight[0, -1] = float("nan")
    real_aminmax = torch.aminmax
    inspected: list[torch.Tensor] = []

    def inspect_slab(slab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inspected.append(slab)
        return real_aminmax(slab)

    monkeypatch.setattr(torch, "aminmax", inspect_slab)

    with pytest.raises(ValueError, match="does not decode to finite dense values"):
        require_finite_dense_weight(weight, architecture="test", path="linear", source="fp8", dtype=weight.dtype)

    assert all(slab.dtype is torch.float32 for slab in inspected)
    assert max(slab.numel() for slab in inspected) <= FINITE_CHECK_FLOAT8_MAX_ELEMENTS


def test_finite_check_scratch_reservation_is_fixed_and_accounts_for_empty_weights() -> None:
    assert finite_check_scratch_bytes((1 << 22,)) == (1 << 16) + 64
    assert finite_check_scratch_bytes((0, 4096)) == 0


@pytest.mark.parametrize(
    "weight",
    [
        (1536, 6144, torch.float32, "contiguous"),
        (2053, 1027, torch.bfloat16, "transposed"),
        (2053, 2054, torch.bfloat16, "strided"),
        (1, FINITE_CHECK_FLOAT8_MAX_ELEMENTS + 1, torch.float8_e4m3fn, "contiguous"),
    ],
    ids=["contiguous-wide", "transposed", "strided", "float8-fallback"],
)
def test_cpu_finite_check_scratch_stays_within_reserved_bytes(weight) -> None:
    # torch's transposed copy allocates a 60x60 block buffer (7,200 B for bf16) on top of the slab it copies.
    # This per-event metric shows that buffer on macOS only: on x86 the operation allocates and frees it
    # within one event. The aminmax test below covers that case on every platform.
    rows, columns, dtype, layout = weight
    tensor = torch.ones((rows, columns), dtype=dtype)
    if layout == "transposed":
        tensor = tensor.t()
    elif layout == "strided":
        tensor = tensor[:, ::2]
    if dtype is torch.float8_e4m3fn:
        tensor[0, 0] = float("nan")
    allowance = finite_check_scratch_bytes(tensor.shape)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profiler:
        if dtype is torch.float8_e4m3fn:
            with pytest.raises(ValueError, match="does not decode to finite dense values"):
                require_finite_dense_weight(tensor, architecture="test", path="linear", source="fp8", dtype=dtype)
        else:
            require_finite_dense_weight(tensor, architecture="test", path="linear", source="int8", dtype=dtype)

    largest_operation = max(abs(event.cpu_memory_usage) for event in profiler.events())
    assert largest_operation <= allowance


def _float8_transposed_view() -> torch.Tensor:
    return torch.ones((2048, 1025), dtype=torch.float8_e4m3fn)[:, :1024].t()


def _float8_strided_transposed_view() -> torch.Tensor:
    return torch.ones((2048, 1025), dtype=torch.float8_e4m3fn)[:, ::2].t()


@pytest.mark.parametrize(
    ("make_weight", "read_in_place"),
    [
        (lambda: torch.ones(3, 4).t(), True),
        (lambda: torch.ones(3, 4, 5).permute(2, 0, 1), True),
        (lambda: torch.ones(3, 4, 5).permute(1, 2, 0), True),
        (_float8_transposed_view, False),
        (_float8_strided_transposed_view, False),
    ],
    ids=["transposed", "cyclic-3d", "cyclic-3d-reverse", "float8-transposed-in-wider-row", "float8-strided-transposed"],
)
def test_the_finite_check_reads_through_row_major_views_never_a_transposed_copy(
    make_weight, read_in_place, monkeypatch
) -> None:
    """Min and max do not depend on element order, so a weight that is contiguous under some order of its
    dimensions is read in place, through the view in memory order. Any other layout is checked in slabs
    that are row-major: ``aminmax`` must never receive a column-major tensor, because it copies one
    internally through torch's transposed copy, which allocates a block buffer on top of the slab."""
    weight = make_weight()
    assert not weight.is_contiguous()
    real_aminmax = torch.aminmax
    inspected: list[torch.Tensor] = []

    def inspect_slab(slab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inspected.append(slab)
        return real_aminmax(slab)

    monkeypatch.setattr(torch, "aminmax", inspect_slab)
    bad = float("nan") if weight.dtype is torch.float8_e4m3fn else float("inf")

    require_finite_dense_weight(weight, architecture="test", path="linear", source="int8", dtype=weight.dtype)
    weight[(-1,) * weight.dim()] = bad
    with pytest.raises(ValueError, match="does not decode to finite dense values"):
        require_finite_dense_weight(weight, architecture="test", path="linear", source="int8", dtype=weight.dtype)

    assert inspected
    assert all(slab.is_contiguous() for slab in inspected)
    if read_in_place:
        storage = weight.untyped_storage().data_ptr()
        assert all(slab.untyped_storage().data_ptr() == storage for slab in inspected)


def test_finite_check_out_of_memory_propagates(monkeypatch) -> None:
    def fail_aminmax(_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise torch.cuda.OutOfMemoryError("synthetic allocation failure")

    monkeypatch.setattr(torch, "aminmax", fail_aminmax)

    with pytest.raises(torch.cuda.OutOfMemoryError, match="synthetic allocation failure"):
        require_finite_dense_weight(
            torch.ones(4), architecture="test", path="linear", source="nvfp4", dtype=torch.float32
        )
