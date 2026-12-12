"""The FP8 file's table layout: its config and its block modulation tables, as the transformer names them."""

import json

import pytest
import torch

from invokeai.backend.kandinsky_image_sr.checkpoint import (
    TABLE_LAYOUT_CONFIG_KEY,
    transformer_config,
    transformer_config_from_table_layout,
    translate_table_layout,
)
from tests.backend.kandinsky_image_sr.checkpoint_fixtures import BAKED_OUT_CONFIG, TABLE_LAYOUT_CONFIG, TINY_CONFIG


def metadata(**change: object) -> dict[str, str]:
    return {TABLE_LAYOUT_CONFIG_KEY: json.dumps({**TABLE_LAYOUT_CONFIG, **change})}


def test_the_layouts_config_becomes_the_baked_output_transformer_config() -> None:
    assert transformer_config_from_table_layout(metadata()) == transformer_config(
        TINY_CONFIG, baked_out_modulation=True
    )


def test_an_absent_weight_quantization_is_accepted() -> None:
    raw = {key: value for key, value in TABLE_LAYOUT_CONFIG.items() if key != "weight_quantization"}
    assert transformer_config_from_table_layout({TABLE_LAYOUT_CONFIG_KEY: json.dumps(raw)})["baked_out_modulation"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"baked_modulation": None}, "computes its modulation at run time"),  # JSON null; absence is tested below
        ({"baked_modulation": False}, "computes its modulation at run time"),
        ({"weight_quantization": "float8_e5m2"}, "weight_quantization 'float8_e5m2' is not supported"),
        ({"model_dim": 65}, "is not a whole number of 32-wide heads"),
        ({"surprise": 1}, r"unknown \['surprise'\]"),
        ({"baked_out_modulation": True}, r"unknown \['baked_out_modulation'\]"),
    ],
)
def test_a_config_the_loader_cannot_run_is_refused_with_the_reason(change: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        transformer_config_from_table_layout(metadata(**change))


def test_the_unbaked_build_is_pointed_at_the_builds_that_load() -> None:
    raw = {key: value for key, value in TABLE_LAYOUT_CONFIG.items() if key != "baked_modulation"}
    with pytest.raises(
        ValueError,
        match=r"Install the FP8 file with baked modulation \(kandinsky_image_sr_2\.0_fp8\.safetensors\), .*GGUF or INT8 ConvRot build instead\.$",
    ):
        transformer_config_from_table_layout({TABLE_LAYOUT_CONFIG_KEY: json.dumps(raw)})


def test_a_file_config_never_bakes_the_output_modulation() -> None:
    assert transformer_config(TINY_CONFIG)["baked_out_modulation"] is False
    assert transformer_config(TINY_CONFIG, baked_out_modulation=True)["baked_out_modulation"] is True
    without_time_dim = {key: value for key, value in TINY_CONFIG.items() if key != "time_dim"}
    with pytest.raises(ValueError, match=r"missing \['time_dim'\]"):
        transformer_config(without_time_dim)
    with pytest.raises(ValueError, match=r"unknown \['baked_out_modulation'\]"):
        transformer_config({**TINY_CONFIG, "baked_out_modulation": True})


def test_a_blocks_table_keeps_its_self_attention_and_feed_forward_thirds_in_order() -> None:
    rows, dim = 2, BAKED_OUT_CONFIG["model_dim"]
    # Self-attention, cross-attention and feed-forward (shift, scale, gate) in that order: three `3 * dim` thirds,
    # each filled with its own value, the second row 10 higher.
    table = torch.cat([torch.full((rows, 3 * dim), float(value)) for value in (1, 2, 3)], dim=1)
    table[1] += 10
    other = torch.zeros(3)

    translated = translate_table_layout(
        {"visual_transformer_blocks.7.visual_modulation.table": table, "time_embed_table": other}, BAKED_OUT_CONFIG
    )

    assert list(translated) == ["visual_transformer_blocks.7.visual_modulation_table", "time_embed_table"]
    expected = torch.cat([torch.full((rows, 3 * dim), 1.0), torch.full((rows, 3 * dim), 3.0)], dim=1)
    expected[1] += 10
    assert torch.equal(translated["visual_transformer_blocks.7.visual_modulation_table"], expected)
    assert translated["time_embed_table"] is other


def test_the_header_tensors_identification_reads_translate_by_shape() -> None:
    dim = BAKED_OUT_CONFIG["model_dim"]
    table = torch.empty(2, 9 * dim, device="meta", dtype=torch.float32)
    translated = translate_table_layout(
        {"visual_transformer_blocks.0.visual_modulation.table": table}, BAKED_OUT_CONFIG
    )
    assert translated["visual_transformer_blocks.0.visual_modulation_table"].shape == (2, 6 * dim)


@pytest.mark.parametrize("shape", [(2, 8 * 64), (2, 6 * 64), (9 * 64,)])
def test_a_table_that_is_not_nine_model_dims_wide_is_refused(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="not one 576-wide row"):
        translate_table_layout(
            {"visual_transformer_blocks.0.visual_modulation.table": torch.zeros(shape)}, BAKED_OUT_CONFIG
        )


def test_a_block_holding_both_names_is_refused() -> None:
    state_dict = {
        "visual_transformer_blocks.0.visual_modulation.table": torch.zeros(2, 9 * 64),
        "visual_transformer_blocks.0.visual_modulation_table": torch.zeros(2, 6 * 64),
    }
    with pytest.raises(ValueError, match="both"):
        translate_table_layout(state_dict, BAKED_OUT_CONFIG)
