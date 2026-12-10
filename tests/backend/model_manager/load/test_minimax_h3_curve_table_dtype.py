"""The AdaLN-pruned H3 transformer's curve table must load as float32 whatever the file stores.

`MiniMaxH3PrunedTransformer3DModel` declares `adaln_t_table` float32, and `_curve_temb` lerps it
with a float32 weight. The loader's `load_state_dict(..., assign=True)` keeps the *file's* dtype,
though, and community repacks store the table bf16: `torch.lerp` then refuses the mixed dtypes on
the first denoise step ("expected dtype c10::BFloat16 for `weight` but got dtype float").
"""

import pytest
import torch
from safetensors.torch import save_file

from tests.backend.model_manager.load.test_minimax_h3_int8_loading import (  # noqa: F401 (autouse fixture)
    _load,
    _restore_attention_processor,
    _tiny_remote_code_state_dict,
)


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
    # The block stack is not an island: it keeps the file's dtype.
    assert model.transformer_blocks[0].norm1.weight.dtype == torch.bfloat16
    assert model.transformer_blocks[0].attn.to_q.weight.dtype == torch.bfloat16
