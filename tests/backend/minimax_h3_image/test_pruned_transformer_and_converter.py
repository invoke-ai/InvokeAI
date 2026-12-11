"""Tests for the MiniMax-H3-Image single-file converter and the AdaLN-pruned image transformer.

The real layout comes from the header fixture of Comfy-Org's int8-convrot build; the arithmetic (qkv split,
SwiGLU swap, head-bank decode, curve equivalence) runs on tiny synthetic tensors with independently computed
expectations.
"""

import json
from pathlib import Path

import accelerate
import pytest
import torch
from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformer2DModel

from invokeai.backend.minimax_h3.rocm_causal_conv3d import _decomposed_forward
from invokeai.backend.minimax_h3_image.transformer_pruned import (
    MiniMaxH3ImagePrunedTransformer2DModel,
    minimax_h3_image_pruned_params,
)
from invokeai.backend.model_manager.load.model_loaders.minimax_h3_state_dict_utils import (
    convert_minimax_h3_image_checkpoint,
    decode_pdd_head_bank,
    minimax_h3_image_key_conversion,
)
from invokeai.backend.quantization.int8_convrot import swap_in_int8_linears
from invokeai.backend.quantization.single_file_checkpoint import SingleFileCheckpoint
from tests.backend.model_manager.load.state_dicts.minimax_h3_image_pruned_int8_keys import markers as fixture_markers
from tests.backend.model_manager.load.state_dicts.minimax_h3_image_pruned_int8_keys import state_dict_keys

_DTYPES = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I8": torch.int8,
    "U8": torch.uint8,
}


def _fixture_state_dict() -> dict[str, torch.Tensor]:
    """The real file's layout: meta tensors, except the `.comfy_quant` blobs, which carry their real JSON."""
    sd: dict[str, torch.Tensor] = {}
    for key, (shape, dtype) in state_dict_keys.items():
        if key.endswith(".comfy_quant"):
            blob = json.dumps(fixture_markers[key[: -len(".comfy_quant")]]).encode()
            sd[key] = torch.frombuffer(bytearray(blob), dtype=torch.uint8)
        else:
            sd[key] = torch.empty(shape, dtype=_DTYPES[dtype], device="meta")
    return sd


def test_fixture_converts_and_loads_strictly_into_the_pruned_model() -> None:
    converted, markers = convert_minimax_h3_image_checkpoint(_fixture_state_dict())
    params = minimax_h3_image_pruned_params(converted)
    assert params["num_layers"] == 50
    assert params["num_refiner_layers"] == 2
    assert params["num_pdd_heads"] == 6
    assert (params["hidden_size"], params["num_attention_heads"], params["attention_head_dim"]) == (5376, 56, 128)
    assert (params["ffn_dim"], params["text_dim"], params["in_channels"]) == (14336, 5120, 24)
    assert (params["adaln_curve_grid"], params["adaln_curve_dim"]) == (1025, 8)

    # 50 blocks x (to_q, to_k, to_v, to_out.0, ff.net.0.proj, ff.net.2); the refiner and the heads are not quantized.
    assert len(markers) == 50 * 6
    assert markers["transformer_blocks.7.attn.to_v"]["convrot_groupsize"] == 256

    with accelerate.init_empty_weights():
        model = MiniMaxH3ImagePrunedTransformer2DModel(**params)
    swap_in_int8_linears(model, converted, markers)
    # Strict: any missing or unexpected key (the file's rope.inv_freq / comfy_attention.config, an unconverted
    # head bank, a stray scale) raises.
    model.load_state_dict(converted, strict=True, assign=True)
    assert model.pdd_proj_out[5].weight.shape == (96, 5376)


def test_key_conversion_feeds_single_file_recover() -> None:
    sd = _fixture_state_dict()
    checkpoint = SingleFileCheckpoint.recover(
        sd,
        what="MiniMax-H3-Image",
        header_layers={},
        int8_in_header=False,
        int8=True,
        accept_int4=False,
        nvfp4=False,
        scaled_fp8=False,
        convert=minimax_h3_image_key_conversion(),
    )
    converted, markers = convert_minimax_h3_image_checkpoint(_fixture_state_dict())
    assert dict(checkpoint.int8_layers) == markers
    assert set(checkpoint.state_dict) == set(converted)


def test_key_conversion_rekeys_header_layer_entries() -> None:
    layers = minimax_h3_image_key_conversion().layers(
        {
            "blocks.3.attn.qkv_proj": "qkv",
            "blocks.3.mlp.fc1": "fc1",
            "final_layer.video_out": "head",
            "blocks.3.attn.comfy_attention": "config",
        }
    )
    assert layers == {
        "transformer_blocks.3.attn.to_q": "qkv",
        "transformer_blocks.3.attn.to_k": "qkv",
        "transformer_blocks.3.attn.to_v": "qkv",
        "transformer_blocks.3.ff.net.0.proj": "fc1",
    }


def _tiny_head_checkpoint(**extra: torch.Tensor) -> dict[str, torch.Tensor]:
    """Just enough of a file for the converter: patch projection (patch_dim 4) and a 6-head bank."""
    sd = {
        "video_patch_proj.weight": torch.randn(8, 4),
        "final_layer.video_out.weight": torch.randn(24, 8),
        "final_layer.video_out.bias": torch.randn(24),
    }
    sd.update(extra)
    return sd


def test_converter_splits_fused_qkv_and_fans_out_scales_and_markers() -> None:
    marker = b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 4}'
    qkv = torch.arange(12 * 4, dtype=torch.float32).reshape(12, 4)
    scale = torch.arange(12, dtype=torch.float32).reshape(12, 1) + 100
    sd = _tiny_head_checkpoint(
        **{
            "blocks.0.attn.qkv_proj.weight": qkv.to(torch.int8),
            "blocks.0.attn.qkv_proj.weight_scale": scale,
            "blocks.0.attn.qkv_proj.comfy_quant": torch.frombuffer(bytearray(marker), dtype=torch.uint8),
        }
    )
    converted, markers = convert_minimax_h3_image_checkpoint(sd)

    for i, proj in enumerate(("to_q", "to_k", "to_v")):
        rows = slice(4 * i, 4 * i + 4)
        assert torch.equal(converted[f"transformer_blocks.0.attn.{proj}.weight"], qkv[rows].to(torch.int8))
        assert torch.equal(converted[f"transformer_blocks.0.attn.{proj}.weight_scale"], scale[rows])
        assert markers[f"transformer_blocks.0.attn.{proj}"] == {
            "format": "int8_tensorwise",
            "convrot": True,
            "convrot_groupsize": 4,
        }
    assert not any(k.endswith(".comfy_quant") for k in converted)


def test_converter_swaps_swiglu_halves_of_weights_and_scales_but_not_markers() -> None:
    gate, value = torch.full((4, 3), 1.0), torch.full((4, 3), 2.0)
    gate_scale, value_scale = torch.full((4, 1), 3.0), torch.full((4, 1), 4.0)
    marker = torch.frombuffer(bytearray(b'{"format": "int8_tensorwise"}'), dtype=torch.uint8)
    sd = _tiny_head_checkpoint(
        **{
            "blocks.0.mlp.fc1.weight": torch.cat([gate, value]),
            "blocks.0.mlp.fc1.weight_scale": torch.cat([gate_scale, value_scale]),
            "blocks.0.mlp.fc1.comfy_quant": marker,
            "token_refiner.blocks.0.mlp.fc1.weight": torch.cat([gate, value]),
        }
    )
    converted, markers = convert_minimax_h3_image_checkpoint(sd)

    w = converted["transformer_blocks.0.ff.net.0.proj.weight"]
    assert torch.equal(w[:4], value) and torch.equal(w[4:], gate)
    s = converted["transformer_blocks.0.ff.net.0.proj.weight_scale"]
    assert torch.equal(s[:4], value_scale) and torch.equal(s[4:], gate_scale)
    r = converted["token_refiner.refiner_blocks.0.ff.net.0.proj.weight"]
    assert torch.equal(r[:4], value) and torch.equal(r[4:], gate)
    assert markers == {"transformer_blocks.0.ff.net.0.proj": {"format": "int8_tensorwise"}}


def test_converter_drops_computed_and_moduleless_tensors() -> None:
    sd = _tiny_head_checkpoint(
        **{"rope.inv_freq": torch.randn(2), "blocks.0.attn.comfy_attention.config": torch.zeros(37, dtype=torch.uint8)}
    )
    converted, _ = convert_minimax_h3_image_checkpoint(sd)
    assert not any("inv_freq" in k or "comfy_attention" in k for k in converted)


def test_head_bank_decodes_to_full_head_plus_offsets() -> None:
    weight = torch.randn(24, 8)
    bias = torch.randn(24)
    heads = decode_pdd_head_bank(weight, bias, patch_dim=4)

    assert sorted(heads) == sorted(f"pdd_proj_out.{k}.{p}" for k in range(6) for p in ("weight", "bias"))
    # Head 0 is the first row block as stored; head k is block 0 plus block k.
    assert torch.equal(heads["pdd_proj_out.0.weight"], weight[0:4])
    assert torch.equal(heads["pdd_proj_out.0.bias"], bias[0:4])
    for k in range(1, 6):
        assert torch.allclose(heads[f"pdd_proj_out.{k}.weight"], weight[0:4] + weight[4 * k : 4 * k + 4])
        assert torch.allclose(heads[f"pdd_proj_out.{k}.bias"], bias[0:4] + bias[4 * k : 4 * k + 4])


def test_head_bank_is_decoded_in_float32_from_a_bf16_bank() -> None:
    heads = decode_pdd_head_bank(torch.randn(24, 8).bfloat16(), torch.randn(24).bfloat16(), patch_dim=4)
    assert {t.dtype for t in heads.values()} == {torch.float32}


def test_quantized_head_bank_is_dequantized_before_decoding() -> None:
    codes = torch.randint(-100, 100, (24, 8), dtype=torch.int8)
    scale = torch.rand(24, 1) + 0.5
    sd = _tiny_head_checkpoint(
        **{
            "final_layer.video_out.weight": codes,
            "final_layer.video_out.weight_scale": scale,
            "final_layer.video_out.comfy_quant": torch.frombuffer(
                bytearray(b'{"format": "int8_tensorwise", "convrot": false}'), dtype=torch.uint8
            ),
        }
    )
    converted, markers = convert_minimax_h3_image_checkpoint(sd)
    dense = codes.float() * scale
    assert torch.allclose(converted["pdd_proj_out.2.weight"], dense[0:4] + dense[8:12], atol=1e-5)
    assert markers == {}
    assert not any(k.startswith("proj_out") or "weight_scale" in k for k in converted)


def test_head_bank_with_the_wrong_row_count_is_refused() -> None:
    with pytest.raises(ValueError, match="6 heads of 4 rows"):
        decode_pdd_head_bank(torch.randn(20, 8), torch.randn(20), patch_dim=4)
    sd = _tiny_head_checkpoint(
        **{"final_layer.video_out.weight": torch.randn(20, 8), "final_layer.video_out.bias": torch.randn(20)}
    )
    with pytest.raises(ValueError, match="6 heads"):
        convert_minimax_h3_image_checkpoint(sd)


def test_video_checkpoints_with_audio_tensors_are_refused() -> None:
    with pytest.raises(ValueError, match="no audio stream"):
        convert_minimax_h3_image_checkpoint(_tiny_head_checkpoint(**{"audio_patch_proj.weight": torch.randn(8, 4)}))
    with pytest.raises(ValueError, match="no audio stream"):
        convert_minimax_h3_image_checkpoint(
            _tiny_head_checkpoint(**{"final_layer.audio_out.weight": torch.randn(4, 8)})
        )


# hidden 8, 2 heads x head_dim 8 (inner 16; 6 * rope_freq_dim rotary channels), ffn 16, 1 block + 1 refiner block, patch_dim 4, 3 PDD heads, curve [5, 3]
TINY = {
    "num_attention_heads": 2,
    "attention_head_dim": 8,
    "hidden_size": 8,
    "num_layers": 1,
    "num_refiner_layers": 1,
    "ffn_dim": 16,
    "in_channels": 1,
    "text_dim": 6,
    "rope_freq_dim": 1,
    "num_pdd_heads": 3,
}
GRID, CURVE_DIM = 5, 3


def _tiny_inputs() -> dict[str, torch.Tensor]:
    # 3 text rows (tag 1, timestep 0) then 4 image rows (tag 0, timestep 1)
    return {
        "hidden_states": torch.randn(1, 4, 4),
        "encoder_hidden_states": torch.randn(1, 3, 6),
        "timestep_indices": torch.tensor([0, 0, 0, 1, 1, 1, 1]),
        "token_tags": torch.tensor([1, 1, 1, 0, 0, 0, 0]),
        "position_ids": torch.randint(0, 4, (7, 3)),
        "image_indices": torch.tensor([3, 4, 5, 6]),
        "text_indices": torch.tensor([0, 1, 2]),
    }


def test_pruned_model_matches_the_base_model_on_the_curve_grid() -> None:
    """With the curve table sampled from the base model's own time path, the pruned model reproduces the base
    model's output at timesteps on the table grid (t = i / (grid - 1)), for every PDD head."""
    torch.manual_seed(0)
    base = MiniMaxH3ImageTransformer2DModel(
        **TINY, freq_dim=4, time_embed_hidden_dim=8, time_embed_dim=CURVE_DIM
    ).eval()
    # The table stores the curve AFTER the SiLU the base AdaLN modules apply.
    grid_t = torch.arange(GRID, dtype=torch.float32) / (GRID - 1)
    with torch.no_grad():
        table = torch.nn.functional.silu(base.time_embedder(base.time_proj(grid_t)))

    pruned = MiniMaxH3ImagePrunedTransformer2DModel(**TINY, adaln_curve_grid=GRID, adaln_curve_dim=CURVE_DIM).eval()
    pruned_sd = {k: v for k, v in base.state_dict().items() if not k.startswith(("time_embedder.", "time_proj."))}
    pruned_sd["adaln_t_table"] = table
    pruned.load_state_dict(pruned_sd, strict=True)
    for block in pruned.transformer_blocks:
        block.adaln_proj.output_dtype = torch.float32

    inputs = _tiny_inputs()
    timestep = torch.tensor([0.75, 0.25])  # table rows 3 and 1
    for head in range(TINY["num_pdd_heads"]):
        with torch.no_grad():
            expected = base(**inputs, timestep=timestep, pdd_step_index=head).sample
            actual = pruned(**inputs, timestep=timestep, pdd_step_index=head).sample
        assert expected.shape == (1, 4, 4)
        assert torch.allclose(expected, actual, atol=1e-5), f"head {head}"


def test_curve_temb_interpolates_between_rows_and_clamps() -> None:
    model = MiniMaxH3ImagePrunedTransformer2DModel(**TINY, adaln_curve_grid=GRID, adaln_curve_dim=CURVE_DIM)
    table = torch.randn(GRID, CURVE_DIM)
    model.adaln_t_table.copy_(table)
    temb = model._curve_temb(torch.tensor([0.0, 1.0, 0.375, 1.5, -1.0]))  # 0.375 * 4 = row 1.5
    assert torch.allclose(temb[0], table[0])
    assert torch.allclose(temb[1], table[4])
    assert torch.allclose(temb[2], (table[1] + table[2]) / 2)
    assert torch.allclose(temb[3], table[4])
    assert torch.allclose(temb[4], table[0])


def test_fp32_islands_survive_a_bfloat16_load(tmp_path: Path) -> None:
    """`from_pretrained(torch_dtype=bfloat16)` keeps the declared islands float32 and casts the rest."""
    model = MiniMaxH3ImagePrunedTransformer2DModel(**TINY, adaln_curve_grid=GRID, adaln_curve_dim=CURVE_DIM)
    model.save_pretrained(tmp_path)
    loaded = MiniMaxH3ImagePrunedTransformer2DModel.from_pretrained(tmp_path, torch_dtype=torch.bfloat16)

    assert loaded.adaln_t_table.dtype == torch.float32
    assert loaded.proj_in.weight.dtype == torch.float32
    assert loaded.norm_out.linear.weight.dtype == torch.float32
    assert loaded.transformer_blocks[0].adaln_proj.linear.weight.dtype == torch.float32
    assert all(head.weight.dtype == torch.float32 for head in loaded.pdd_proj_out)
    assert loaded.rope.inv_freq.dtype == torch.float32
    assert loaded.context_embedder.weight.dtype == torch.bfloat16
    assert loaded.transformer_blocks[0].attn.to_q.weight.dtype == torch.bfloat16


class _Int8Stub(torch.nn.Module):
    """Stands in for an int8-swapped linear: its `weight` is int8, and it records the dtype it is fed."""

    def __init__(self, linear: torch.nn.Linear) -> None:
        super().__init__()
        self.register_buffer("weight", torch.ones_like(linear.weight, dtype=torch.int8))
        self.seen: list[torch.dtype] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen.append(x.dtype)
        return x @ self.weight.to(x.dtype).T


def test_text_enters_in_the_block_stack_dtype_when_context_embedder_is_int8(tmp_path: Path) -> None:
    MiniMaxH3ImagePrunedTransformer2DModel(**TINY, adaln_curve_grid=GRID, adaln_curve_dim=CURVE_DIM).save_pretrained(
        tmp_path
    )
    model = MiniMaxH3ImagePrunedTransformer2DModel.from_pretrained(tmp_path, torch_dtype=torch.bfloat16).eval()
    stub = _Int8Stub(model.context_embedder)
    model.context_embedder = stub
    for block in model.transformer_blocks:
        block.adaln_proj.output_dtype = torch.bfloat16

    inputs = {k: (v.float() if v.is_floating_point() else v) for k, v in _tiny_inputs().items()}
    with torch.no_grad():
        out = model(**inputs, timestep=torch.tensor([0.5, 0.5]), pdd_step_index=0).sample
    assert stub.seen == [torch.bfloat16]
    assert torch.isfinite(out.float()).all()


def test_image_causal_conv_decomposition_matches_stock() -> None:
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import MiniMaxH3ImageCausalConv3d

    torch.manual_seed(2)
    conv = MiniMaxH3ImageCausalConv3d(4, 8, kernel_size=3, spatial_padding=1, temporal_padding=2)
    x = torch.randn(1, 4, 5, 10, 14)
    assert torch.allclose(MiniMaxH3ImageCausalConv3d.forward(conv, x), _decomposed_forward(conv, x), atol=1e-5)
