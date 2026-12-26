"""Generated scaled-FP8 checkpoints retain bounded, order-consistent fallback decoding on reload."""

import logging

import pytest
import torch

from invokeai.backend.quantization.fp8_scaled import INVOKEAI_GENERATED_FP8_HINT, fold_transient_bytes
from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint
from invokeai.backend.util.state_dict_loading import load_state_dict_ignoring_extras


def _recover_generated(state_dict: dict[str, torch.Tensor], paths: list[str]) -> SingleFileCheckpoint:
    return SingleFileCheckpoint.recover(
        state_dict,
        what="generated test checkpoint",
        header_layers={path: {"format": "float8_e4m3fn", INVOKEAI_GENERATED_FP8_HINT: True} for path in paths},
        int8_in_header=False,
        int8=True,
        accept_int4=False,
        nvfp4=True,
        scaled_fp8=True,
    )


def _install(
    checkpoint: SingleFileCheckpoint,
    model: torch.nn.Module,
    *,
    dtype: torch.dtype,
    dense: bool,
    reserve_calls: list[tuple[int, int]],
) -> None:
    checkpoint.install(
        model,
        dtype,
        keep_fp8=False,
        dense=dense,
        reserve=lambda cache_bytes, *, host_bytes_needed: reserve_calls.append((cache_bytes, host_bytes_needed)),
        load=lambda state_dict: load_state_dict_ignoring_extras(
            model, state_dict, source="generated test checkpoint", assign=True
        ),
        logger=logging.getLogger(__name__),
        skip_patterns=(),
    )


@pytest.mark.parametrize("dense", [False, True], ids=["normal-fallback", "dense-fallback"])
def test_generated_marker_decodes_fp32_scale_before_fp16_cast(dense: bool) -> None:
    # 100 * 1e-8 is representable in fp16, while the scale alone rounds to zero in fp16.
    state_dict = {
        "proj.weight": torch.full((2, 2), 100, dtype=torch.float8_e4m3fn),
        "proj.weight_scale": torch.tensor(1e-8, dtype=torch.float32),
    }
    checkpoint = _recover_generated(state_dict, ["proj", "text_encoder.unrelated"])
    with torch.device("meta"):
        model = torch.nn.Module()
        model.proj = torch.nn.Linear(2, 2, bias=False)
    _install(checkpoint, model, dtype=torch.float16, dense=dense, reserve_calls=[])

    assert torch.count_nonzero(model.proj.weight).item() == 4
    torch.testing.assert_close(model.proj.weight, torch.full((2, 2), 1e-6, dtype=torch.float16))


@pytest.mark.parametrize("dense", [False, True], ids=["normal-fallback", "dense-fallback"])
def test_generated_fallback_uses_scale_mapping_order_and_reserves_its_fp32_slab(monkeypatch, dense: bool) -> None:
    from invokeai.backend.quantization import single_file_checkpoint

    shape = (512, 512)
    state_dict = {
        # This state-dict scale order deliberately differs from the sorted marker/frozenset order.
        "zeta.weight": torch.ones(shape, dtype=torch.float8_e4m3fn),
        "zeta.weight_scale": torch.tensor(2.0, dtype=torch.float32),
        "alpha.weight": torch.ones(shape, dtype=torch.float8_e4m3fn),
        "alpha.weight_scale": torch.tensor(1.0, dtype=torch.float32),
    }
    generated_slab_peak = max(
        fold_transient_bytes(state_dict[f"{path}.weight"], state_dict[f"{path}.weight_scale"], slab_elements=1 << 17)
        for path in ("zeta", "alpha")
    )
    checkpoint = _recover_generated(state_dict, ["alpha", "zeta"])
    with torch.device("meta"):
        model = torch.nn.Module()
        model.zeta = torch.nn.Linear(shape[1], shape[0], bias=False)
        model.alpha = torch.nn.Linear(shape[1], shape[0], bias=False)

    observed_scales: list[float] = []
    decode = single_file_checkpoint.dequantize_generated_fp8_weight

    def observe_decode(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        observed_scales.append(float(scale.item()))
        return decode(weight, scale, dtype)

    monkeypatch.setattr(single_file_checkpoint, "dequantize_generated_fp8_weight", observe_decode)
    reserve_calls: list[tuple[int, int]] = []
    _install(checkpoint, model, dtype=torch.float16, dense=dense, reserve_calls=reserve_calls)

    assert observed_scales == [2.0, 1.0]
    assert len(reserve_calls) == 1
    assert reserve_calls[0][1] >= generated_slab_peak


@pytest.mark.parametrize("dense", [False, True], ids=["normal-fallback", "dense-fallback"])
def test_mixed_generated_and_published_fallback_keeps_mapping_order(monkeypatch, dense: bool) -> None:
    from invokeai.backend.quantization import single_file_checkpoint

    state_dict = {
        "before.weight": torch.ones((2, 2), dtype=torch.float8_e4m3fn),
        "before.weight_scale": torch.tensor(1.0, dtype=torch.float32),
        "generated.weight": torch.ones((2, 2), dtype=torch.float8_e4m3fn),
        "generated.weight_scale": torch.tensor(2.0, dtype=torch.float32),
        "after.weight": torch.ones((2, 2), dtype=torch.float8_e4m3fn),
        "after.weight_scale": torch.tensor(3.0, dtype=torch.float32),
    }
    checkpoint = _recover_generated(state_dict, ["generated"])
    with torch.device("meta"):
        model = torch.nn.Module()
        for path in ("before", "generated", "after"):
            model.add_module(path, torch.nn.Linear(2, 2, bias=False))

    events: list[tuple[str, float]] = []
    published_decode = single_file_checkpoint.dequantize_fp8_scaled
    generated_decode = single_file_checkpoint.dequantize_generated_fp8_weight

    def observe_published(
        weights: dict[str, torch.Tensor], layers: dict[str, object], dtype: torch.dtype
    ) -> dict[str, torch.Tensor]:
        events.extend((path, float(layer.weight_scale.item())) for path, layer in layers.items())
        return published_decode(weights, layers, dtype)

    def observe_generated(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        events.append(("generated", float(scale.item())))
        return generated_decode(weight, scale, dtype)

    monkeypatch.setattr(single_file_checkpoint, "dequantize_fp8_scaled", observe_published)
    monkeypatch.setattr(single_file_checkpoint, "dequantize_generated_fp8_weight", observe_generated)
    _install(checkpoint, model, dtype=torch.float16, dense=dense, reserve_calls=[])

    assert events == [("before", 1.0), ("generated", 2.0), ("after", 3.0)]
