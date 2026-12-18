"""H3's float32 islands, the pruned model's curve table first, must load float32 whatever the file stores.

`MiniMaxH3PrunedTransformer3DModel` declares `adaln_t_table` float32, and `_curve_temb` lerps it
with a float32 weight. The loader's `load_state_dict(..., assign=True)` keeps the *file's* dtype,
though, and community repacks store the table bf16: `torch.lerp` then refuses the mixed dtypes on
the first denoise step ("expected dtype c10::BFloat16 for `weight` but got dtype float").
"""

import pytest
import torch
from safetensors.torch import save_file

from tests.backend.model_manager.load.test_minimax_h3_int8_loading import (  # noqa: F401 (autouse fixture)
    HIDDEN,
    _load,
    _restore_attention_processor,
    _tiny_remote_code_state_dict,
)
from tests.fixtures.quantized_payloads import comfy_quant_marker


@pytest.mark.parametrize("table_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_the_curve_table_loads_float32_and_interpolates(tmp_path, table_dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict()
    sd["adaln_t_table"] = sd["adaln_t_table"].to(table_dtype)
    path = tmp_path / "minimax_h3_pruned.safetensors"
    save_file(sd, str(path))

    model = _load(path)

    assert model.adaln_t_table.dtype == torch.float32
    # The file's values, upcast -- not re-derived or re-rounded.
    torch.testing.assert_close(model.adaln_t_table, sd["adaln_t_table"].to(torch.float32), rtol=0, atol=0)

    # Exactly between grid rows 1 and 2 of the 5-row table: the mean of the two.
    temb = model._curve_temb(torch.tensor([0.375]))
    expected = (model.adaln_t_table[1] + model.adaln_t_table[2]) / 2
    torch.testing.assert_close(temb[0], expected)


@pytest.mark.parametrize(
    ("source_key", "module"),
    [
        ("video_patch_proj", "proj_in"),
        ("audio_patch_proj", "audio_proj_in"),
        ("final_layer.video_out", "proj_out"),
        ("final_layer.audio_out", "audio_proj_out"),
    ],
)
def test_a_bf16_head_loads_float32(tmp_path, source_key: str, module: str) -> None:
    """The patch projections and output heads are float32 islands too. A repack storing them bf16
    loaded fine and ran them bf16 -- each casts its input to its own weight dtype -- so the
    precision loss went unnoticed."""
    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict()
    for key in [k for k in sd if k.startswith((f"{source_key}.", "blocks.0."))]:
        sd[key] = sd[key].to(torch.bfloat16)
    path = tmp_path / "minimax_h3_pruned.safetensors"
    save_file(sd, str(path))

    model = _load(path)

    head = getattr(model, module)
    assert head.weight.dtype == torch.float32
    assert head.bias.dtype == torch.float32
    torch.testing.assert_close(head.weight, sd[f"{source_key}.weight"].to(torch.float32), rtol=0, atol=0)
    # The block stack is not an island: it keeps the file's dtype.
    assert model.transformer_blocks[0].norm1.weight.dtype == torch.bfloat16
    assert model.transformer_blocks[0].attn.to_q.weight.dtype == torch.bfloat16


def _quantize_unrotated(sd: dict[str, torch.Tensor], source_key: str) -> torch.Tensor:
    """Store a layer as plain `int8_tensorwise` (no rotation, so any input width); returns the weight it decodes to."""
    codes = torch.randint(-127, 128, sd[f"{source_key}.weight"].shape, dtype=torch.int8)
    scale = torch.rand(codes.shape[0], 1) / 127
    sd[f"{source_key}.weight"], sd[f"{source_key}.weight_scale"] = codes, scale
    sd[f"{source_key}.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise", "convrot": False})
    return codes.float() * scale


def test_int8_islands_compute_like_the_dense_weights(tmp_path) -> None:
    """Kept packed, an int8 AdaLN projection cast the timestep embedding to int8, and its in-place dequantization
    then overwrote the stored codes, so the second denoise step read different weights from the first."""
    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict()
    block = _quantize_unrotated(sd, "blocks.0.adaln_proj.linear")
    out = _quantize_unrotated(sd, "final_layer.adaln_proj.linear")
    head = _quantize_unrotated(sd, "final_layer.video_out")
    path = tmp_path / "minimax_h3_pruned.safetensors"
    save_file(sd, str(path))
    model = _load(path)

    temb = torch.full((1, block.shape[1]), 0.5)
    rows = torch.randn(1, 2, HIDDEN)
    expected_block = temb @ block.T + sd["blocks.0.adaln_proj.linear.bias"]
    shift, scale = (temb @ out.T + sd["final_layer.adaln_proj.linear.bias"]).chunk(2, dim=-1)
    for _ in range(2):
        modulation = torch.cat(model.transformer_blocks[0].adaln_proj(temb), dim=-1)
        torch.testing.assert_close(modulation.flatten(), expected_block.flatten())
        normed = model.norm_out.norm(rows)
        torch.testing.assert_close(
            model.norm_out(rows, temb, torch.zeros(2, dtype=torch.long)), normed * (1 + scale) + shift
        )
    for module, dense in (
        (model.transformer_blocks[0].adaln_proj.linear, block),
        (model.norm_out.linear, out),
        (model.proj_out, head),
    ):
        torch.testing.assert_close(module.weight.data, dense, rtol=0, atol=0)


@pytest.mark.parametrize("scale_shape", [(), (1,), (1, 1)], ids=str)
def test_an_int8_output_norm_loads_under_any_per_tensor_scale(tmp_path, scale_shape: tuple[int, ...]) -> None:
    """Each spelling passes the scale-layout check. `[1, 1]` then decoded the norm to `[1, N]`, which the strict
    load refused."""
    sd = _tiny_remote_code_state_dict()
    sd["final_layer.norm.weight"] = torch.ones(HIDDEN, dtype=torch.int8)
    sd["final_layer.norm.weight_scale"] = torch.full(scale_shape, 0.25)
    sd["final_layer.norm.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise", "convrot": False})
    path = tmp_path / "minimax_h3_pruned.safetensors"
    save_file(sd, str(path))

    model = _load(path)

    torch.testing.assert_close(model.norm_out.norm.weight.data, torch.full((HIDDEN,), 0.25), rtol=0, atol=0)


def test_a_dense_island_with_a_stale_int8_marker_is_refused(tmp_path) -> None:
    """Decoding it would multiply a weight that is already dense by its leftover scale."""
    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict()
    sd["final_layer.video_out.weight"] = _quantize_unrotated(sd, "final_layer.video_out").to(torch.bfloat16)
    path = tmp_path / "minimax_h3_pruned.safetensors"
    save_file(sd, str(path))

    with pytest.raises(ValueError, match="'proj_out' is marked int8_tensorwise but its weight is torch.bfloat16"):
        _load(path)


def test_the_full_model_widens_its_own_islands(tmp_path) -> None:
    """The full model's list differs from the pruned one's: its timestep MLP is an island, its AdaLN is not."""
    sd = {key: tensor.to(torch.bfloat16) for key, tensor in _tiny_remote_code_state_dict().items()}
    del sd["adaln_t_table"]
    # The timestep widths are not read from the file, so these are the released model's.
    freq_dim, time_hidden, time_dim = 256, 5376, 2688
    for layer, width_in, width_out in (("proj_in", freq_dim, time_hidden), ("proj_out", time_hidden, time_dim)):
        sd[f"time_embedder.{layer}.weight"] = torch.zeros(width_out, width_in, dtype=torch.bfloat16)
        sd[f"time_embedder.{layer}.bias"] = torch.zeros(width_out, dtype=torch.bfloat16)
    for prefix in ("blocks.0", "final_layer"):
        key = f"{prefix}.adaln_proj.linear.weight"
        sd[key] = torch.zeros(sd[key].shape[0], time_dim, dtype=torch.bfloat16)
    path = tmp_path / "minimax_h3_full.safetensors"
    save_file(sd, str(path))

    model = _load(path, pruned=False)

    assert model.time_embedder.linear_1.weight.dtype == torch.float32
    assert model.time_embedder.linear_2.weight.dtype == torch.float32
    assert model.proj_out.weight.dtype == torch.float32
    assert model.transformer_blocks[0].adaln_proj.linear.weight.dtype == torch.bfloat16
    assert model.norm_out.linear.weight.dtype == torch.bfloat16
