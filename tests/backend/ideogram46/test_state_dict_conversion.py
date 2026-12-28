"""The original-layout checkpoint formats converted onto diffusers' transformer, checked on real numbers.

A tiny `Ideogram46Transformer2DModel` is written out the way each release stores it -- fused `qkv`, `o`, and the
quantization side channel beside each weight -- and converted back. The released-header tests beside this one pin the
real files' layout; these pin that the conversion keeps every value and its scale together.
"""

import json

import pytest
import torch

from invokeai.backend.ideogram46.state_dict import convert_ideogram46_state_dict
from tests.backend.ideogram46.state_layout import original_layout
from tests.backend.ideogram46.tiny import tiny_transformer

HIDDEN = 32  # attention_head_dim 16 x 2 heads
PROJECTIONS = ("to_q", "to_k", "to_v")


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_a_dense_original_layout_converts_to_the_models_own_state_dict(prefix: str) -> None:
    model = tiny_transformer()

    converted = convert_ideogram46_state_dict(original_layout(model, prefix=prefix))

    expected = model.state_dict()
    assert converted.keys() == expected.keys()
    for key, value in expected.items():
        torch.testing.assert_close(converted[key], value, rtol=0, atol=0)
    model.load_state_dict(converted, strict=True)


def test_the_diffusers_layout_passes_through() -> None:
    model = tiny_transformer()

    converted = convert_ideogram46_state_dict(dict(model.state_dict()))

    assert converted.keys() == model.state_dict().keys()


def _fp8_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = weight.abs().amax(dim=1).clamp(min=1e-6) / 448.0
    return (weight / scale[:, None]).to(torch.float8_e4m3fn), scale


def test_row_scales_follow_their_rows_through_the_split() -> None:
    """A per-row scale decodes the fused weight; each third of it must decode the matching third of the weight."""
    model = tiny_transformer()
    sd = original_layout(model)
    fused = sd["layers.0.attention.qkv.weight"]
    codes, scale = _fp8_rows(fused)
    sd["layers.0.attention.qkv.weight"], sd["layers.0.attention.qkv.weight_scale"] = codes, scale

    converted = convert_ideogram46_state_dict(sd)

    decoded_fused = codes.float() * scale[:, None]
    for i, projection in enumerate(PROJECTIONS):
        path = f"layers.0.attention.{projection}"
        part = converted[f"{path}.weight"].float() * converted[f"{path}.weight_scale"][:, None]
        torch.testing.assert_close(part, decoded_fused[i * HIDDEN : (i + 1) * HIDDEN], rtol=0, atol=0)


def test_a_per_tensor_scale_and_a_marker_go_to_all_three_projections() -> None:
    sd = original_layout(tiny_transformer())
    marker = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)
    sd["layers.0.attention.qkv.weight_scale"] = torch.tensor(0.5)
    sd["layers.0.attention.qkv.comfy_quant"] = marker

    converted = convert_ideogram46_state_dict(sd)

    for projection in PROJECTIONS:
        path = f"layers.0.attention.{projection}"
        assert converted[f"{path}.weight_scale"] == 0.5
        torch.testing.assert_close(converted[f"{path}.comfy_quant"], marker, rtol=0, atol=0)


def test_nf4_blocks_decode_to_the_same_weights_after_the_split() -> None:
    """The fused nf4 weight, dequantized, against the three nf4 weights the split makes, each with its own statistics."""
    bnb = pytest.importorskip("bitsandbytes")
    from bitsandbytes.functional import QuantState, dequantize_4bit, quantize_4bit

    model = tiny_transformer()
    sd = original_layout(model)
    fused = sd["layers.0.attention.qkv.weight"].to(torch.float32)
    # Blocks of 32 make each 32-wide row one whole block, as each 4608-wide row of the release is 72 blocks of 64, so
    # every projection is whole blocks. Rows shorter than a block also decode wrongly in bitsandbytes' Linux CPU kernel.
    packed, state = quantize_4bit(fused, blocksize=32, quant_type="nf4")
    sd["layers.0.attention.qkv.weight"] = packed
    for suffix, value in state.as_dict(packed=True).items():
        sd[f"layers.0.attention.qkv.weight.{suffix}"] = value

    converted = convert_ideogram46_state_dict(sd)

    expected = dequantize_4bit(packed, state)
    for i, projection in enumerate(PROJECTIONS):
        path = f"layers.0.attention.{projection}.weight"
        part_state = QuantState.from_dict(
            {
                suffix: converted[f"{path}.{suffix}"]
                for suffix in ("absmax", "quant_map", "quant_state.bitsandbytes__nf4")
            },
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(
            dequantize_4bit(converted[path], part_state), expected[i * HIDDEN : (i + 1) * HIDDEN], rtol=0, atol=0
        )
    assert bnb is not None


def test_an_unknown_side_channel_on_the_fused_weight_is_refused_not_dropped() -> None:
    sd = original_layout(tiny_transformer())
    sd["layers.0.attention.qkv.mystery"] = torch.zeros(3)

    with pytest.raises(ValueError, match="no known way to split"):
        convert_ideogram46_state_dict(sd)


def test_a_weight_that_is_both_fused_and_split_is_refused() -> None:
    sd = original_layout(tiny_transformer())
    sd["layers.0.attention.qkv.weight_scale"] = torch.ones(3 * HIDDEN)
    sd["layers.0.attention.to_q.weight_scale"] = torch.ones(HIDDEN)

    with pytest.raises(ValueError, match="both fused and split"):
        convert_ideogram46_state_dict(sd)
