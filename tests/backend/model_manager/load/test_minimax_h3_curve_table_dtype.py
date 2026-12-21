"""H3's float32 islands, the pruned model's curve table first, must load float32 whatever the file stores.

`MiniMaxH3PrunedTransformer3DModel` declares `adaln_t_table` float32, and `_curve_temb` lerps it
with a float32 weight. The loader's `load_state_dict(..., assign=True)` keeps the *file's* dtype,
though, and community repacks store the table bf16: `torch.lerp` then refuses the mixed dtypes on
the first denoise step ("expected dtype c10::BFloat16 for `weight` but got dtype float").
"""

import sys
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from invokeai.app.invocations.minimax_h3.minimax_h3_denoise import dequant_reservation_bytes
from invokeai.backend.minimax_h3.adaln_overlay import MiniMaxH3AdaLNOverlay, apply_minimax_h3_adaln_overlay
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from tests.backend.model_manager.load.test_minimax_h3_int8_loading import (  # noqa: F401 (autouse fixture)
    HIDDEN,
    _load,
    _restore_attention_processor,
    _tiny_remote_code_state_dict,
)
from tests.fixtures.quantized_payloads import comfy_quant_marker, quantize_convrot

# torch's CPU bf16 GEMM faults with an illegal instruction on part of the Windows CI fleet (tests/AGENTS.md).
_WIN32_BF16_REASON = "torch CPU bf16 matmul faults on some Windows CI runners (illegal instruction)"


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


def _tiny_full_state_dict() -> dict[str, torch.Tensor]:
    """The tiny checkpoint as a full model, all bf16: a timestep MLP and wide AdaLN instead of the curve table."""
    sd = {key: tensor.to(torch.bfloat16) for key, tensor in _tiny_remote_code_state_dict().items()}
    del sd["adaln_t_table"]
    # The timestep widths are not read from the file, so these are the released model's.
    freq_dim, time_hidden, time_dim = 256, 5376, 2688
    for layer, width_in, width_out in (("proj_in", freq_dim, time_hidden), ("proj_out", time_hidden, time_dim)):
        sd[f"time_embedder.{layer}.weight"] = torch.randn(width_out, width_in, dtype=torch.bfloat16) / width_in**0.5
        sd[f"time_embedder.{layer}.bias"] = torch.zeros(width_out, dtype=torch.bfloat16)
    for prefix in ("blocks.0", "final_layer"):
        key = f"{prefix}.adaln_proj.linear.weight"
        sd[key] = torch.randn(sd[key].shape[0], time_dim, dtype=torch.bfloat16) / time_dim**0.5
    return sd


def test_the_full_model_widens_its_own_islands(tmp_path) -> None:
    """The full model's list differs from the pruned one's: its timestep MLP is an island, its AdaLN is not."""
    sd = _tiny_full_state_dict()
    path = tmp_path / "minimax_h3_full.safetensors"
    save_file(sd, str(path))

    model = _load(path, pruned=False)

    assert model.time_embedder.linear_1.weight.dtype == torch.float32
    assert model.time_embedder.linear_2.weight.dtype == torch.float32
    assert model.proj_out.weight.dtype == torch.float32
    assert model.transformer_blocks[0].adaln_proj.linear.weight.dtype == torch.bfloat16
    assert model.norm_out.linear.weight.dtype == torch.bfloat16


def _quantize_rotated(sd: dict[str, torch.Tensor], source_key: str, group_size: int) -> torch.Tensor:
    payload = quantize_convrot(sd[f"{source_key}.weight"].float(), group_size=group_size)
    sd[f"{source_key}.weight"], sd[f"{source_key}.weight_scale"] = payload.codes, payload.scale
    sd[f"{source_key}.comfy_quant"] = comfy_quant_marker(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group_size}
    )
    return payload.dequantized


def _forward_inputs() -> dict[str, Any]:
    """Drawn from the global generator, so call it after seeding."""
    return {
        "hidden_states": torch.randn(1, 2, 4),
        "audio_hidden_states": torch.randn(1, 1, 4),
        "encoder_hidden_states": torch.randn(1, 2, 6),
        "timestep": torch.tensor([0.4]),
        "timestep_indices": torch.zeros(5, dtype=torch.long),
        "position_ids": torch.arange(5)[:, None].expand(5, 3),
        "token_tags": torch.tensor([1, 1, 0, 0, 2]),
        "text_indices": torch.tensor([0, 1]),
        "video_indices": torch.tensor([2, 3]),
        "audio_indices": torch.tensor([4]),
        "return_dict": False,
    }


@pytest.mark.parametrize(
    "stream_dtype",
    [
        pytest.param(torch.bfloat16, marks=pytest.mark.skipif(sys.platform == "win32", reason=_WIN32_BF16_REASON)),
        torch.float16,
    ],
)
@pytest.mark.parametrize(
    ("source_key", "pruned"),
    [
        ("condition_proj", True),
        ("condition_proj", False),
        # What Comfy-Org's full int8 releases store: rotated in groups of 64.
        ("blocks.0.adaln_proj.linear", False),
        ("final_layer.adaln_proj.linear", False),
    ],
)
def test_a_forward_with_an_int8_layer_matches_the_dense_one(
    tmp_path, pruned: bool, source_key: str, stream_dtype: torch.dtype
) -> None:
    """The vendored forwards cast these layers' inputs to the weight's dtype, so a packed one computed in int8."""
    torch.manual_seed(0)
    sd = _tiny_remote_code_state_dict() if pruned else _tiny_full_state_dict()
    # Norms wider than the stack: the dtype to compute in must not be read from them.
    sd = {key: tensor.to(torch.float32 if "norm" in key and not pruned else stream_dtype) for key, tensor in sd.items()}
    decoded = (
        _quantize_unrotated(sd, source_key)
        if source_key == "condition_proj"
        else _quantize_rotated(sd, source_key, group_size=64)
    )
    save_file(sd, str(tmp_path / "int8.safetensors"))
    del sd[f"{source_key}.weight_scale"], sd[f"{source_key}.comfy_quant"]
    sd[f"{source_key}.weight"] = decoded.to(stream_dtype)
    save_file(sd, str(tmp_path / "dense.safetensors"))

    quantized, dense = (_load(tmp_path / f"{name}.safetensors", pruned=pruned) for name in ("int8", "dense"))
    with torch.no_grad():
        inputs = _forward_inputs()
        expected = dense(**inputs)
        outputs = [quantized(**inputs) for _ in range(2)]
    for output, repeated, reference in zip(*outputs, expected, strict=True):
        assert torch.equal(output, repeated)
        # A packed layer dequantizes in the stream's precision, so it rounds differently from the dense weight.
        error = torch.linalg.norm(output - reference) / torch.linalg.norm(reference)
        assert error < 0.03


def test_the_full_model_keeps_int8_block_adaln_packed(tmp_path) -> None:
    """It is 13 GB of the released full int8 files, and twice that decoded to bf16."""
    torch.manual_seed(0)
    # A float32 stack, so the forward stays off CPU bf16 matmul.
    sd = {key: tensor.float() for key, tensor in _tiny_full_state_dict().items()}
    _quantize_rotated(sd, "blocks.0.adaln_proj.linear", group_size=64)
    path = tmp_path / "minimax_h3_full_int8.safetensors"
    save_file(sd, str(path))

    model = _load(path, pruned=False)
    model.transformer_blocks[0].adaln_proj(torch.randn(1, 2688))

    torch.testing.assert_close(
        model.state_dict()["transformer_blocks.0.adaln_proj.linear.weight"],
        sd["blocks.0.adaln_proj.linear.weight"],
        rtol=0,
        atol=0,
    )


def _block_linears(sd: dict[str, torch.Tensor], adaln: bool) -> list[str]:
    return [
        key.removesuffix(".weight")
        for key, tensor in sd.items()
        if key.startswith("blocks.")
        and key.endswith(".weight")
        and tensor.dim() == 2
        and (adaln or ".adaln_proj." not in key)
    ]


def _block_input_dtypes(model: torch.nn.Module) -> dict[str, torch.dtype]:
    """The input dtypes of the first block's AdaLN, attention and FFN in one forward, under the cache's wrappers."""
    apply_custom_layers_to_model(model)
    seen: dict[str, torch.dtype] = {}
    block = model.transformer_blocks[0]
    adaln = getattr(block, "adaln_proj", None)
    modules = {"adaln": adaln.linear if adaln is not None else None, "attention": block.attn, "ffn": block.ff}
    for name, module in modules.items():
        if module is not None:
            module.register_forward_pre_hook(lambda _m, args, name=name: seen.update({name: args[0].dtype}))
    torch.manual_seed(0)
    with torch.no_grad():
        model(**_forward_inputs())
    return seen


@pytest.mark.skipif(sys.platform == "win32", reason=_WIN32_BF16_REASON)
@pytest.mark.parametrize("wide_bias", ["blocks.0.adaln_proj.linear.bias", "condition_proj.bias"])
def test_a_wider_bias_does_not_widen_the_stack(tmp_path, wide_bias: str) -> None:
    """The working-memory estimate prices the dequantized weights at the stack's 16-bit width. A repack storing one
    quantized layer's bias float32 made that layer, and from `condition_proj` the whole stream, compute float32."""
    torch.manual_seed(0)
    sd = _tiny_full_state_dict()
    _quantize_rotated(sd, "blocks.0.adaln_proj.linear", group_size=64)
    _quantize_unrotated(sd, "condition_proj")
    sd[wide_bias] = sd[wide_bias].to(torch.float32)
    save_file(sd, str(tmp_path / "int8.safetensors"))
    model = _load(tmp_path / "int8.safetensors", pruned=False)

    assert _block_input_dtypes(model) == {"adaln": torch.bfloat16, "attention": torch.bfloat16, "ffn": torch.bfloat16}


def test_a_quantized_condition_proj_without_its_bias_names_it(tmp_path) -> None:
    sd = _tiny_full_state_dict()
    _quantize_unrotated(sd, "condition_proj")
    del sd["condition_proj.bias"]
    save_file(sd, str(tmp_path / "int8.safetensors"))

    with pytest.raises(RuntimeError, match='Missing key\\(s\\) in state_dict: "context_embedder.bias"'):
        _load(tmp_path / "int8.safetensors", pruned=False)


def test_the_pruned_releases_f16_adaln_does_not_set_the_stack_dtype(tmp_path) -> None:
    """The released pruned files store the float32-island `adaln_proj` f16 in a bf16 stack. Counted as the stack, it
    decoded an int8 `condition_proj` to f16, which the bf16 token refiner then refused."""
    torch.manual_seed(0)
    sd = {
        key: tensor.to(torch.float16 if ".adaln_proj." in key else torch.bfloat16)
        for key, tensor in _tiny_remote_code_state_dict().items()
    }
    # As released, every block linear but the AdaLN is int8, so the f16 AdaLN outweighs the bf16 norms.
    for layer in [*_block_linears(sd, adaln=False), "condition_proj"]:
        _quantize_unrotated(sd, layer)
    save_file(sd, str(tmp_path / "int8.safetensors"))

    model = _load(tmp_path / "int8.safetensors")

    assert model.context_embedder.weight.dtype == torch.bfloat16


@pytest.mark.skipif(sys.platform == "win32", reason=_WIN32_BF16_REASON)
@pytest.mark.parametrize(
    ("wide_keys", "wide_dtype", "int8_text"),
    [
        (("blocks.0.adaln_proj.linear.bias",), torch.float16, False),
        (("norm", ".bias"), torch.float32, False),
        # Decoded, the text projection has no stored dtype to follow, and neither the norms nor the quantized
        # layers' biases constrain it.
        (("blocks.0.adaln_proj.linear.bias",), torch.float16, True),
        (("norm", ".bias"), torch.float32, True),
    ],
    ids=["f16-adaln-bias", "fp32-norms-and-biases", "f16-adaln-bias-int8-text", "fp32-norms-and-biases-int8-text"],
)
def test_a_fully_quantized_stack_computes_in_the_text_streams_dtype(
    tmp_path, wide_keys: tuple[str, ...], wide_dtype: torch.dtype, int8_text: bool
) -> None:
    """With every block linear int8, the stack's stored floats are a few norms and biases, and a repack can store
    them in any width. The stream's dtype is the dense text projection's, so modulation must use it too: an f16
    AdaLN or an fp32 one combined with the bf16 stream promoted the attention and FFN inputs to fp32."""
    torch.manual_seed(0)
    sd = _tiny_full_state_dict()
    for layer in [*_block_linears(sd, adaln=True), *(["condition_proj"] if int8_text else [])]:
        _quantize_unrotated(sd, layer)
    for key in sd:
        if key.startswith("blocks.") and any(part in key for part in wide_keys) and sd[key].is_floating_point():
            if not key.endswith("_scale"):
                sd[key] = sd[key].to(wide_dtype)
    save_file(sd, str(tmp_path / "int8.safetensors"))
    model = _load(tmp_path / "int8.safetensors", pruned=False)

    assert _block_input_dtypes(model) == {"adaln": torch.bfloat16, "attention": torch.bfloat16, "ffn": torch.bfloat16}


@pytest.mark.skipif(sys.platform == "win32", reason=_WIN32_BF16_REASON)
def test_a_wider_block_norm_does_not_set_the_pruned_curve_modulation_dtype(tmp_path) -> None:
    """The pruned model read its modulation dtype off the first block's `norm1`, so one fp32 norm made every
    block's attention and FFN run fp32."""
    sd = {key: tensor.to(torch.bfloat16) for key, tensor in _tiny_remote_code_state_dict().items()}
    sd["blocks.0.norm1.weight"] = sd["blocks.0.norm1.weight"].float()
    save_file(sd, str(tmp_path / "pruned.safetensors"))
    model = _load(tmp_path / "pruned.safetensors")

    # Its AdaLN is a float32 island, so only the stream's consumers are checked.
    dtypes = _block_input_dtypes(model)
    assert (dtypes["attention"], dtypes["ffn"]) == (torch.bfloat16, torch.bfloat16)


def test_a_full_int8_base_takes_only_a_final_layer_overlay(tmp_path) -> None:
    """Its block AdaLN stays packed, so the hybrid cannot overlay a block. The final AdaLN is decoded at load,
    so an overlay of it alone applies and is undone afterwards."""
    torch.manual_seed(0)
    sd = _tiny_full_state_dict()
    _quantize_rotated(sd, "blocks.0.adaln_proj.linear", group_size=64)
    save_file(sd, str(tmp_path / "base.safetensors"))
    base = _load(tmp_path / "base.safetensors", pruned=False)
    overlay_path = tmp_path / "ref2va.safetensors"
    overlay_sd = _tiny_full_state_dict()
    save_file(overlay_sd, str(overlay_path))

    def overlay(start_block: int, final: bool) -> dict[str, torch.Tensor]:
        selection = MiniMaxH3AdaLNOverlay.selection_path(overlay_path, start_block, 0, final)
        return MiniMaxH3AdaLNOverlay.load_model(selection).tensors_for(None)

    original = base.norm_out.linear.weight.detach().clone()
    with apply_minimax_h3_adaln_overlay(base, overlay(1, final=True)):
        torch.testing.assert_close(
            base.norm_out.linear.weight, overlay_sd["final_layer.adaln_proj.linear.weight"], rtol=0, atol=0
        )
    torch.testing.assert_close(base.norm_out.linear.weight, original, rtol=0, atol=0)

    with pytest.raises(ValueError, match="A full int8 base keeps its AdaLN projections quantized"):
        with apply_minimax_h3_adaln_overlay(base, overlay(0, final=False)):
            pass


@pytest.mark.parametrize("int8_text", [False, True], ids=["dense-fp32-text", "int8-text-fp32-ffn"])
def test_the_dequant_reservation_covers_the_widths_a_forward_materializes(
    tmp_path, monkeypatch, int8_text: bool
) -> None:
    """The denoise node reserved the dequantized weights at bf16 whatever the stream's dtype. An fp32 stream, from
    a dense fp32 text projection or from an fp32 FFN projection as the only dense block linear, materializes them
    at twice that."""
    torch.manual_seed(0)
    sd = {key: tensor.float() for key, tensor in _tiny_full_state_dict().items()}
    _quantize_rotated(sd, "blocks.0.adaln_proj.linear", group_size=64)
    for layer in _block_linears(sd, adaln=False):
        if not (int8_text and layer == "blocks.0.mlp.fc1"):
            _quantize_unrotated(sd, layer)
    if int8_text:
        _quantize_unrotated(sd, "condition_proj")
    save_file(sd, str(tmp_path / "int8.safetensors"))
    model = _load(tmp_path / "int8.safetensors", pruned=False)

    materialized: list[torch.Tensor] = []
    dequantized_weight = Int8ConvrotLinear._dequantized_weight

    def record(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        weight = dequantized_weight(self, device, dtype)
        materialized.append(weight)
        return weight

    monkeypatch.setattr(Int8ConvrotLinear, "_dequantized_weight", record)
    _block_input_dtypes(model)

    assert {weight.dtype for weight in materialized} == {torch.float32}
    # The rotated AdaLN is the widest: its derotation holds two weight-sized tensors.
    peak = max(2 * weight.nelement() * weight.element_size() for weight in materialized)
    assert dequant_reservation_bytes(model) == peak


def test_a_dense_token_refiner_sets_the_dtype_of_a_decoded_text_projection(tmp_path) -> None:
    """It reads the text projection's output before any block. Left out, a bf16 fallback fed its fp16 linears a
    bf16 stream, which the cache's wrappers cast the weights for on every forward."""
    torch.manual_seed(0)
    sd = _tiny_full_state_dict()
    for layer in [*_block_linears(sd, adaln=True), "condition_proj"]:
        _quantize_unrotated(sd, layer)
    for key in [key for key in sd if key.startswith("token_refiner.")]:
        sd[key] = sd[key].to(torch.float16)
    save_file(sd, str(tmp_path / "int8.safetensors"))
    model = _load(tmp_path / "int8.safetensors", pruned=False)
    apply_custom_layers_to_model(model)

    mismatched: list[str] = []
    for name, module in model.token_refiner.named_modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(
                lambda m, args, name=name: mismatched.extend([name] if args[0].dtype != m.weight.dtype else [])
            )
    torch.manual_seed(0)
    with torch.no_grad():
        model(**_forward_inputs())

    assert model.context_embedder.weight.dtype == torch.float16
    assert mismatched == []


@pytest.mark.skipif(sys.platform == "win32", reason=_WIN32_BF16_REASON)
@pytest.mark.parametrize("int8_text", [False, True], ids=["dense-text", "int8-text"])
@pytest.mark.parametrize("adaln_dtype", [torch.float16, torch.float32])
def test_a_dense_block_adaln_in_another_dtype_keeps_the_stream(
    tmp_path, monkeypatch, adaln_dtype: torch.dtype, int8_text: bool
) -> None:
    """A full-model repack that keeps the block AdaLN dense, in another dtype than the bf16 stream: its modulation
    promoted every block's activations, and the quantized linears' dequantized weights, to fp32."""
    torch.manual_seed(0)
    sd = _tiny_full_state_dict()
    for layer in [*_block_linears(sd, adaln=False), *(["condition_proj"] if int8_text else [])]:
        _quantize_unrotated(sd, layer)
    for key in [key for key in sd if key.startswith("blocks.0.adaln_proj.")]:
        sd[key] = sd[key].to(adaln_dtype)
    save_file(sd, str(tmp_path / "int8.safetensors"))
    model = _load(tmp_path / "int8.safetensors", pruned=False)

    materialized: list[torch.Tensor] = []
    dequantized_weight = Int8ConvrotLinear._dequantized_weight
    monkeypatch.setattr(
        Int8ConvrotLinear,
        "_dequantized_weight",
        lambda self, device, dtype: materialized.append(dequantized_weight(self, device, dtype)) or materialized[-1],
    )
    dtypes = _block_input_dtypes(model)

    assert dtypes == {"adaln": adaln_dtype, "attention": torch.bfloat16, "ffn": torch.bfloat16}
    assert {weight.dtype for weight in materialized} == {torch.bfloat16}
    assert dequant_reservation_bytes(model) == max(2 * w.nelement() * w.element_size() for w in materialized)
