import sys

import pytest
import torch
from diffusers.models.transformers.transformer_kandinsky import (
    Kandinsky5RoPE3D,
    Kandinsky5TransformerDecoderBlock,
    fractal_flatten,
)

from invokeai.backend.kandinsky_image_sr.checkpoint import keeps_float32
from invokeai.backend.kandinsky_image_sr.sampling import LATENT_CHANNELS, LATENT_SIZE
from invokeai.backend.kandinsky_image_sr.transformer import (
    KandinskyImageSRBakedBlock,
    KandinskyImageSRBakedTransformer3DModel,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from tests.backend.kandinsky_image_sr.checkpoint_fixtures import BAKED_OUT_CONFIG, TINY_CONFIG, tiny_state_dict


def tiny_model(dtype: torch.dtype = torch.float32) -> KandinskyImageSRBakedTransformer3DModel:
    """The tiny transformer with `dtype` where the release has bf16, float32 where its class keeps float32."""
    model = KandinskyImageSRBakedTransformer3DModel.from_config(TINY_CONFIG)
    state_dict = {k: v if keeps_float32(k) else v.to(dtype) for k, v in tiny_state_dict().items()}
    model.load_state_dict(state_dict, assign=True)
    return model.eval()


def hidden_states(size: int = LATENT_SIZE, batch: int = 1) -> torch.Tensor:
    return torch.randn(batch, 1, size, size, LATENT_CHANNELS, generator=torch.Generator().manual_seed(0)).to(
        torch.bfloat16
    )


# The baked tables only run under bf16 autocast, so bf16 itself is the subject; see tests/AGENTS.md on CPU bf16 GEMMs.
@pytest.mark.skipif(sys.platform == "win32", reason="CPU bf16 GEMM faults on part of the hosted Windows fleet")
def test_forward_under_bf16_autocast_predicts_a_finite_tile_of_the_input_shape() -> None:
    model = tiny_model(torch.bfloat16)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        first = model(hidden_states(), 0.1)
        second = model(hidden_states(), 0.15)
    assert first.shape == (1, 1, LATENT_SIZE, LATENT_SIZE, LATENT_CHANNELS)
    assert bool(torch.isfinite(first.float()).all())
    # The timestep selects a different table row.
    assert not torch.equal(first, second)


def test_forward_without_bf16_autocast_is_refused() -> None:
    model = tiny_model()
    with pytest.raises(ValueError, match="bf16"):
        model(hidden_states(), 0.1)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="bf16"):
        model(hidden_states().float(), 0.1)


def test_a_timestep_without_a_table_row_is_refused() -> None:
    model = tiny_model()
    with pytest.raises(ValueError, match="not baked"):
        model.baked_timestep_index(0.12)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="not baked"):
        model(hidden_states(), 0.12)


def test_a_latent_of_another_size_or_a_batch_is_refused() -> None:
    model = tiny_model()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(ValueError, match="128x128 latents"):
            model(hidden_states(size=64), 0.1)
        with pytest.raises(ValueError, match="one tile per call"):
            model(hidden_states(batch=2), 0.1)


def test_an_unbaked_config_is_refused() -> None:
    with pytest.raises(ValueError, match="baked"):
        KandinskyImageSRBakedTransformer3DModel.from_config({**TINY_CONFIG, "baked_visual_modulation": False})
    config_without_the_flag = {key: value for key, value in TINY_CONFIG.items() if key != "baked_visual_modulation"}
    with pytest.raises(ValueError, match="baked"):
        KandinskyImageSRBakedTransformer3DModel.from_config(config_without_the_flag)


def test_a_bf16_load_keeps_the_tables_and_output_modulation_in_float32(tmp_path) -> None:
    tiny_model().save_pretrained(tmp_path, safe_serialization=True)
    loaded = KandinskyImageSRBakedTransformer3DModel.from_pretrained(tmp_path, torch_dtype=torch.bfloat16)
    assert loaded.time_embed_table.dtype == torch.float32
    assert loaded.visual_transformer_blocks[0].xattn_bias_table.dtype == torch.float32
    assert loaded.out_layer.modulation.out_layer.weight.dtype == torch.float32
    assert loaded.visual_transformer_blocks[0].visual_modulation_table.dtype == torch.bfloat16
    assert loaded.visual_transformer_blocks[0].self_attention.to_query.weight.dtype == torch.bfloat16
    torch.testing.assert_close(loaded.time_embed_table, tiny_state_dict()["time_embed_table"], rtol=0, atol=0)


@pytest.mark.parametrize("baked_out", [False, True], ids=["release-layout", "baked-output"])
def test_partial_loading_puts_the_tables_on_the_compute_device_even_without_a_weight_budget(baked_out: bool) -> None:
    """The forward reads the tables with `index_select`, outside any layer the model cache streams, so they have to
    be resident on the compute device whenever the Linears are not. The meta device stands in for an accelerator."""
    model = tiny_model(torch.bfloat16)
    if baked_out:
        model = baked_out_counterpart(model, one_row_at_a_time(model).float())
    apply_custom_layers_to_model(model)
    CachedModelWithPartialLoad(model, torch.device("meta")).partial_load_to_vram(0)

    on_device = {name for name, tensor in model.state_dict().items() if tensor.is_meta}
    assert {"time_embed_table", "visual_transformer_blocks.1.xattn_bias_table"} <= on_device
    assert "visual_transformer_blocks.1.visual_modulation_table" in on_device
    assert ("out_layer.modulation.table" in on_device) is baked_out
    assert "visual_transformer_blocks.1.self_attention.to_query.weight" not in on_device
    assert model.visual_rope_embeddings.args_0.is_meta


@torch.no_grad()
def test_a_baked_block_computes_what_the_kandinsky5_decoder_block_computes_for_the_zero_text() -> None:
    """The baked block against diffusers' Kandinsky 5 decoder block, in float32 on the CPU: the reference's time
    modulation becomes the block's table, rounded to bf16 as the releases store it, and its cross-attention to the zero
    text becomes the bias table. The zero text's tokens are identical, so that attention gives every query the same
    output: the gated value of the one token. Caught by a swapped shift and scale, a lost gate or a missed bias."""
    torch.manual_seed(0)
    model_dim, ff_dim, time_dim, axes_dims = 64, 128, 32, (16, 8, 8)
    head_dim = sum(axes_dims)
    reference = Kandinsky5TransformerDecoderBlock(model_dim, time_dim, ff_dim, head_dim).eval()
    for parameter in reference.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    time_embed = torch.randn(1, time_dim)
    zero_text = torch.randn(1, 1, model_dim).expand(1, 4, model_dim).contiguous()
    shape = (1, 1, 4, 4)
    rope = Kandinsky5RoPE3D(axes_dims)(shape, tuple(torch.arange(size) for size in shape[1:]))
    visual, rope = fractal_flatten(torch.randn(*shape, model_dim), rope, shape, block_mask=False)

    self_attn, cross_attn, feed_forward = torch.chunk(reference.visual_modulation(time_embed), 3, dim=-1)
    self_attn, feed_forward = self_attn.bfloat16().float(), feed_forward.bfloat16().float()
    _, _, cross_gate = torch.chunk(cross_attn, 3, dim=-1)
    cross_output = reference.cross_attention(torch.randn(1, 7, model_dim), encoder_hidden_states=zero_text)[:, 0]
    reference.visual_modulation.forward = lambda _: torch.cat([self_attn, cross_attn, feed_forward], dim=-1)

    baked = KandinskyImageSRBakedBlock(model_dim, ff_dim, head_dim, num_timesteps=1)
    shared = {k: v for k, v in reference.state_dict().items() if not k.startswith(("visual_modulation", "cross_"))}
    baked.load_state_dict(shared, strict=False)
    baked.visual_modulation_table.copy_(torch.cat([self_attn, feed_forward], dim=-1).bfloat16())
    baked.xattn_bias_table.copy_(cross_gate * cross_output)

    expected = reference(visual, zero_text, time_embed, rope, None)
    torch.testing.assert_close(baked(visual, rope, torch.tensor([0])), expected, rtol=1e-5, atol=1e-5)


def baked_out_counterpart(release: KandinskyImageSRBakedTransformer3DModel, table: torch.Tensor):
    """The release-layout model's weights in the baked-output model: its modulation Linear replaced by `table`."""
    model = KandinskyImageSRBakedTransformer3DModel.from_config(BAKED_OUT_CONFIG)
    state_dict = {k: v for k, v in release.state_dict().items() if not k.startswith("out_layer.modulation.")}
    model.load_state_dict({**state_dict, "out_layer.modulation.table": table}, assign=True)
    return model.eval()


def one_row_at_a_time(release: KandinskyImageSRBakedTransformer3DModel) -> torch.Tensor:
    """The output modulation of every baked timestep, each as the forward computes it (BLAS does not promise that a
    one-row and a many-row matmul accumulate alike)."""
    rows = release.time_embed_table
    return torch.cat([release.out_layer.modulation(rows[index : index + 1]) for index in range(len(rows))])


def test_a_baked_output_modulation_gives_the_output_layer_what_the_modulation_linear_computes() -> None:
    release = tiny_model()
    with torch.no_grad():
        table = one_row_at_a_time(release)
        baked = baked_out_counterpart(release, table)
        visual_embed = torch.randn(1, 1, 4, 4, 64, generator=torch.Generator().manual_seed(5))
        for index in range(len(TINY_CONFIG["baked_timesteps"])):
            expected = release.out_layer(visual_embed, None, release.time_embed_table[index : index + 1])
            actual = baked.out_layer(visual_embed, None, torch.tensor([index]))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # A different row changes the output, so the index does select.
    assert not torch.equal(
        baked.out_layer(visual_embed, None, torch.tensor([0])), baked.out_layer(visual_embed, None, torch.tensor([1]))
    )


@pytest.mark.skipif(sys.platform == "win32", reason="CPU bf16 GEMM faults on part of the hosted Windows fleet")
def test_a_baked_output_modulation_leaves_the_forward_unchanged() -> None:
    release = tiny_model(torch.bfloat16)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        # What the live forward computes: the modulation Linear under bf16 autocast, widened where it is used.
        table = one_row_at_a_time(release).float()
        baked = baked_out_counterpart(release, table)
        for timestep in TINY_CONFIG["baked_timesteps"]:
            torch.testing.assert_close(
                baked(hidden_states(), timestep), release(hidden_states(), timestep), rtol=0, atol=0
            )
