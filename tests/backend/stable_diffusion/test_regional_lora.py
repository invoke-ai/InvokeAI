"""Region LoRAs through attention and through a whole denoise of a tiny SDXL-like UNet."""

from types import SimpleNamespace

import pytest
import torch
from diffusers.models.attention_processor import Attention

from invokeai.app.invocations.sd.denoise_latents import DenoiseLatentsInvocation
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.base_layer_patch import patch_tensors
from invokeai.backend.patches.layers.dora_layer import DoRALayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.layers.region_masked_layer_patch import RegionMaskedLayerPatch
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.region_mask import mask_model_patch
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningMode,
    Range,
    SDXLConditioningInfo,
    TextConditioningData,
    TextConditioningRegions,
)
from invokeai.backend.stable_diffusion.diffusion.custom_atttention import CustomAttnProcessor2_0
from invokeai.backend.stable_diffusion.diffusion.regional_ip_data import RegionalIPData
from invokeai.backend.stable_diffusion.diffusion.regional_lora_data import (
    RegionalLoRAData,
    SpatialRegionMask,
    TextCopyRegionMask,
)
from invokeai.backend.stable_diffusion.diffusion.regional_prompt_data import RegionalPromptData
from invokeai.backend.stable_diffusion.extensions.ip_adapter import IPAdapterAttentionWeights
from invokeai.backend.stable_diffusion.schedulers.schedulers import SCHEDULER_MAP
from tests.fixtures.regional_lora import (
    CROSS_ATTENTION_DIM,
    LORA_PREFIX,
    random_lora,
    tiny_sdxl_unet,
)


def _masked(patch, data: RegionalLoRAData, region: int):
    return mask_model_patch(patch, prefix=LORA_PREFIX, name="test", mask_for_key=data.mask_for_key(region))


def _left_half(height: int, width: int) -> torch.Tensor:
    mask = torch.zeros(1, 1, height, width)
    mask[..., : width // 2] = 1
    return mask


# Attention: a hard mask at the query resolution must split the image tokens exactly.


class _CrossAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.attn2 = Attention(query_dim=8, cross_attention_dim=8, heads=2, dim_head=4)
        apply_custom_layers_to_model(self)


def _attention_run(model, global_loras=(), region_masks=(), region_loras=(), prompt_masks=None, encoder_mask=None):
    """Cross-attention of 16 image tokens over 6 text tokens. `region_loras` holds `(lora, region)` pairs."""
    generator = torch.Generator().manual_seed(1)
    hidden_states = torch.randn(2, 16, 8, generator=generator)
    text = torch.randn(2, 6, 8, generator=generator)
    data = RegionalLoRAData(list(region_masks)) if region_masks else None
    model.attn2.set_processor(CustomAttnProcessor2_0(regional_lora_data=data))
    kwargs = {}
    if prompt_masks is not None:
        regions = TextConditioningRegions(masks=prompt_masks, ranges=[Range(0, 3), Range(3, 6)])
        kwargs["regional_prompt_data"] = RegionalPromptData([regions, regions], torch.device("cpu"), torch.float32)
        kwargs["percent_through"] = 0.0
    specs = [(lora, 1.0) for lora in global_loras]
    specs += [(_masked(lora, data, region), 1.0) for lora, region in region_loras]
    with (
        torch.no_grad(),
        LayerPatcher.apply_smart_model_patches(
            model, specs, LORA_PREFIX, torch.float32, force_sidecar_patching=bool(global_loras and not region_loras)
        ),
    ):
        return model.attn2(hidden_states, encoder_hidden_states=text, attention_mask=encoder_mask, **kwargs)


def _kv_lora(model, seed: int):
    return random_lora(model, seed, include=r"attn2\.to_[kv]$")


def _inside_left(output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    grid = output.reshape(output.shape[0], 4, 4, -1)
    return grid[:, :, :2], grid[:, :, 2:]


def _prompt_masks() -> torch.Tensor:
    top = torch.zeros(1, 1, 4, 4)
    top[..., :2, :] = 1
    return torch.cat([top, 1 - top], dim=1)


@pytest.mark.parametrize("with_prompt_mask", [False, True])
@pytest.mark.parametrize("with_encoder_mask", [False, True])
def test_region_changes_text_keys_and_values_only_for_tokens_inside_it(with_prompt_mask, with_encoder_mask):
    model = _CrossAttention()
    lora = _kv_lora(model, seed=2)
    context = {}
    if with_prompt_mask:
        context["prompt_masks"] = _prompt_masks()
    if with_encoder_mask:
        encoder_mask = torch.zeros(2, 1, 6)
        encoder_mask[0, :, 5] = -10000.0
        context["encoder_mask"] = encoder_mask

    plain = _attention_run(model, **context)
    patched = _attention_run(model, global_loras=[lora], **context)
    regional = _attention_run(model, region_masks=[_left_half(4, 4)], region_loras=[(lora, 0)], **context)

    assert not torch.allclose(plain, patched, atol=1e-3)
    torch.testing.assert_close(_inside_left(regional)[0], _inside_left(patched)[0])
    torch.testing.assert_close(_inside_left(regional)[1], _inside_left(plain)[1])


def test_two_regions_read_their_own_text_copy():
    model = _CrossAttention()
    first, second = _kv_lora(model, seed=2), _kv_lora(model, seed=3)
    left = _left_half(4, 4)

    regional = _attention_run(model, region_masks=[left, 1 - left], region_loras=[(first, 0), (second, 1)])

    torch.testing.assert_close(_inside_left(regional)[0], _inside_left(_attention_run(model, [first]))[0])
    torch.testing.assert_close(_inside_left(regional)[1], _inside_left(_attention_run(model, [second]))[1])


def test_cross_attention_bias_weights_the_copies_and_never_drops_a_whole_row():
    soft = torch.full((1, 1, 2, 2), 0.25)
    data = RegionalLoRAData([soft, _left_half(2, 2)])

    bias = data.get_cross_attn_bias(4, 3, torch.device("cpu"), torch.float16)

    assert bias.shape == (1, 4, 9)
    assert bias.dtype == torch.float16
    # Left column: the regions add up to 1.25, which leaves nothing for the base.
    torch.testing.assert_close(bias[0, 0].exp(), torch.tensor([0, 0.25, 1.0]).repeat_interleave(3).half())
    torch.testing.assert_close(bias[0, 1].exp(), torch.tensor([0.75, 0.25, 0]).repeat_interleave(3).half())


def test_ip_adapter_still_applies_beside_region_loras():
    model = _CrossAttention()
    lora = _kv_lora(model, seed=2)
    generator = torch.Generator().manual_seed(5)
    hidden_states = torch.randn(2, 16, 8, generator=generator)
    text = torch.randn(2, 6, 8, generator=generator)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6)
        ip_weights = SimpleNamespace(to_k_ip=torch.nn.Linear(8, 8), to_v_ip=torch.nn.Linear(8, 8))
    adapter = IPAdapterAttentionWeights(ip_adapter_weights=ip_weights, skip=False, negative=False)
    image_embeds = torch.randn(2, 1, 4, 8, generator=generator)

    def run(data: RegionalLoRAData | None, scale: float):
        model.attn2.set_processor(CustomAttnProcessor2_0([adapter], regional_lora_data=data))
        ip_data = RegionalIPData(
            image_prompt_embeds=[image_embeds],
            scales=[scale],
            masks=[torch.ones(1, 1, 4, 4)],
            dtype=torch.float32,
            device=torch.device("cpu"),
            cond_mode=ConditioningMode.Both,
        )
        specs = [] if data is None else [(_masked(lora, data, 0), 1.0)]
        global_specs = [(lora, 1.0)] if data is None else []
        with (
            torch.no_grad(),
            LayerPatcher.apply_smart_model_patches(
                model, global_specs + specs, LORA_PREFIX, torch.float32, force_sidecar_patching=data is None
            ),
        ):
            return model.attn2(hidden_states, encoder_hidden_states=text, regional_ip_data=ip_data)

    patched = run(None, scale=1.0)
    regional = run(RegionalLoRAData([torch.ones(1, 1, 4, 4)]), scale=1.0)

    assert not torch.allclose(patched, run(None, scale=0.0), atol=1e-3)
    torch.testing.assert_close(regional, patched)


# A whole denoise.


def _conditioning(cond_tokens=7, uncond_tokens=7, regions=None) -> TextConditioningData:
    generator = torch.Generator().manual_seed(4)

    def info(tokens: int) -> SDXLConditioningInfo:
        return SDXLConditioningInfo(
            embeds=torch.randn(1, tokens, CROSS_ATTENTION_DIM, generator=generator),
            pooled_embeds=torch.randn(1, 16, generator=generator),
            add_time_ids=torch.tensor([[64.0, 64.0, 0.0, 0.0, 64.0, 64.0]]),
        )

    return TextConditioningData(info(uncond_tokens), info(cond_tokens), None, regions, guidance_scale=3.0)


def _denoise(
    unet,
    *,
    size=(8, 8),
    global_loras=(),
    region_masks=(),
    region_loras=(),
    conditioning=None,
    sequential=False,
    force_sidecar=True,
):
    scheduler_class, extra_config = SCHEDULER_MAP["euler"]
    scheduler = scheduler_class(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", **extra_config)
    init = DenoiseLatentsInvocation.init_scheduler(
        scheduler, device=torch.device("cpu"), steps=2, denoising_start=0.0, denoising_end=1.0, seed=0
    )
    pipeline = DenoiseLatentsInvocation.create_pipeline(unet, scheduler)
    pipeline.invokeai_diffuser.sequential_guidance = sequential
    data = RegionalLoRAData(list(region_masks)) if region_masks else None
    specs = [(lora, 1.0) for lora in global_loras]
    specs += [(_masked(lora, data, region), 1.0) for lora, region in region_loras]
    with (
        torch.no_grad(),
        LayerPatcher.apply_smart_model_patches(
            unet, specs, LORA_PREFIX, torch.float32, force_sidecar_patching=force_sidecar and bool(global_loras)
        ),
    ):
        return pipeline.latents_from_embeddings(
            latents=torch.zeros(1, 4, *size),
            scheduler_step_kwargs=init.scheduler_step_kwargs,
            conditioning_data=conditioning or _conditioning(),
            noise=torch.randn(1, 4, *size, generator=torch.Generator().manual_seed(0)),
            seed=0,
            timesteps=init.timesteps,
            init_timestep=init.init_timestep,
            callback=lambda _: None,
            regional_lora_data=data,
        )


def _close(a: torch.Tensor, b: torch.Tensor) -> None:
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def _assert_differs(a: torch.Tensor, b: torch.Tensor) -> None:
    assert (a - b).abs().max() > 1e-2


@pytest.fixture(scope="module")
def unet():
    return tiny_sdxl_unet()


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("size", [(8, 8), (9, 13), (10, 6)])
def test_full_mask_equals_the_global_lora_and_empty_mask_equals_none(unet, size, sequential):
    lora = random_lora(unet, seed=2)
    run = {"size": size, "sequential": sequential}
    plain = _denoise(unet, **run)
    patched = _denoise(unet, global_loras=[lora], **run)

    full = _denoise(unet, region_masks=[torch.ones(1, 1, *size)], region_loras=[(lora, 0)], **run)
    empty = _denoise(unet, region_masks=[torch.zeros(1, 1, *size)], region_loras=[(lora, 0)], **run)
    half = _denoise(unet, region_masks=[_left_half(*size)], region_loras=[(lora, 0)], **run)

    _assert_differs(patched, plain)
    _close(full, patched)
    _close(empty, plain)
    _assert_differs(half, plain)
    _assert_differs(half, patched)


@pytest.mark.parametrize("kind", ["dora", "lokr"])
def test_full_mask_equals_the_global_lora_for_other_layer_types(unet, kind):
    lora = random_lora(unet, seed=2, kind=kind)
    patched = _denoise(unet, global_loras=[lora])

    full = _denoise(unet, region_masks=[torch.ones(1, 1, 8, 8)], region_loras=[(lora, 0)])

    _assert_differs(patched, _denoise(unet))
    _close(full, patched)


@pytest.mark.parametrize("sequential", [False, True])
def test_two_region_loras(unet, sequential):
    first, second = random_lora(unet, seed=2), random_lora(unet, seed=3)
    ones, zeros = torch.ones(1, 1, 8, 8), torch.zeros(1, 1, 8, 8)
    run = {"sequential": sequential}

    only_first = _denoise(unet, region_masks=[ones, zeros], region_loras=[(first, 0), (second, 1)], **run)
    only_second = _denoise(unet, region_masks=[zeros, ones], region_loras=[(first, 0), (second, 1)], **run)
    both = _denoise(
        unet, region_masks=[_left_half(8, 8), 1 - _left_half(8, 8)], region_loras=[(first, 0), (second, 1)], **run
    )

    _close(only_first, _denoise(unet, global_loras=[first], **run))
    _close(only_second, _denoise(unet, global_loras=[second], **run))
    _assert_differs(both, only_first)
    _assert_differs(both, only_second)


def test_two_loras_in_one_full_region_stack_like_global_loras(unet):
    first, second = random_lora(unet, seed=2), random_lora(unet, seed=3, kind="lokr")

    regional = _denoise(unet, region_masks=[torch.ones(1, 1, 8, 8)], region_loras=[(first, 0), (second, 0)])

    _close(regional, _denoise(unet, global_loras=[first, second]))


def test_region_lora_beside_a_global_lora(unet):
    first, second = random_lora(unet, seed=2), random_lora(unet, seed=3)

    regional = _denoise(
        unet,
        global_loras=[first],
        region_masks=[torch.ones(1, 1, 8, 8)],
        region_loras=[(second, 0)],
        force_sidecar=True,
    )

    _close(regional, _denoise(unet, global_loras=[first, second]))


def test_full_mask_equals_the_global_lora_with_regional_prompts(unet):
    lora = random_lora(unet, seed=2)
    regions = TextConditioningRegions(
        masks=torch.cat([_left_half(8, 8), 1 - _left_half(8, 8)], dim=1), ranges=[Range(0, 3), Range(3, 7)]
    )

    def run(**kwargs):
        return _denoise(unet, conditioning=_conditioning(regions=regions), **kwargs)

    patched = run(global_loras=[lora])
    full = run(region_masks=[torch.ones(1, 1, 8, 8)], region_loras=[(lora, 0)])

    _assert_differs(run(), _denoise(unet))
    _assert_differs(patched, run())
    _close(full, patched)


@pytest.mark.parametrize("cond_tokens", [7, 11])
def test_sequential_and_batched_guidance_agree(unet, cond_tokens):
    lora = random_lora(unet, seed=2)

    def run(sequential: bool):
        return _denoise(
            unet,
            region_masks=[_left_half(8, 8)],
            region_loras=[(lora, 0)],
            conditioning=_conditioning(cond_tokens=cond_tokens),
            sequential=sequential,
        )

    _close(run(False), run(True))


def test_patches_and_cached_tensors_are_restored(unet):
    lora = random_lora(unet, seed=2)
    tensors = [(owner, name, tensor) for layer in lora.layers.values() for owner, name, tensor in patch_tensors(layer)]
    layers = dict(lora.layers)

    _denoise(unet, region_masks=[_left_half(8, 8)], region_loras=[(lora, 0)])

    assert lora.layers == layers
    assert all(getattr(owner, name) is tensor for owner, name, tensor in tensors)
    assert all(getattr(module, "get_num_patches", lambda: 0)() == 0 for module in unet.modules())
    assert CustomAttnProcessor2_0 not in {type(processor) for processor in unet.attn_processors.values()}


def _random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _lora_layer(out_features: int, in_features: int, seed: int = 1) -> LoRALayer:
    return LoRALayer(
        up=_random(out_features, 2, seed=seed),
        mid=None,
        down=_random(2, in_features, seed=seed + 1),
        alpha=None,
        bias=None,
    )


class _ConvModel(torch.nn.Module):
    def __init__(self, **conv_args):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.conv = torch.nn.Conv2d(4, 6, **{"kernel_size": 3, "padding": 1, **conv_args})
        apply_custom_layers_to_model(self)


@pytest.mark.parametrize(
    ("num_tokens", "grid"), [(9 * 13, (9, 13)), (5 * 7, (5, 7)), (3 * 4, (3, 4)), (2 * 2, (2, 2)), (1, (1, 1))]
)
def test_token_outputs_are_matched_to_the_unet_level(num_tokens, grid):
    assert SpatialRegionMask(torch.ones(1, 1, 9, 13)).token_grid(num_tokens) == grid


def test_unknown_token_count_is_refused():
    with pytest.raises(ValueError, match="no UNet level"):
        SpatialRegionMask(torch.ones(1, 1, 8, 8)).for_output(torch.zeros(1, 17, 4))


@pytest.mark.parametrize("size", [(1, 3), (2, 3), (5, 7)])
def test_complementary_masks_still_add_up_to_one_after_resizing(size):
    mask = (_random(1, 1, 9, 13) > 0).float()
    output = torch.zeros(1, 2, *size)

    total = SpatialRegionMask(mask).for_output(output) + SpatialRegionMask(1 - mask).for_output(output)

    torch.testing.assert_close(total, torch.ones(1, 1, *size))


def test_mask_broadcasts_over_tokens_and_feature_maps():
    mask = torch.zeros(1, 1, 2, 2)
    mask[..., 0] = 1
    region = SpatialRegionMask(mask)

    assert region.for_output(torch.zeros(3, 4, 5)).flatten().tolist() == [1, 0, 1, 0]
    assert region.for_output(torch.zeros(3, 5, 2, 2, dtype=torch.float16)).dtype == torch.float16
    assert region.for_output(torch.zeros(3, 4, 5)).shape == (1, 4, 1)


def test_text_copy_mask_selects_one_copy():
    mask = TextCopyRegionMask(copy_index=1, num_copies=3).for_output(torch.zeros(2, 6, 4))

    assert mask.shape == (1, 6, 1)
    assert mask.flatten().tolist() == [0, 0, 1, 1, 0, 0]
    with pytest.raises(ValueError, match="equally long copies"):
        TextCopyRegionMask(copy_index=1, num_copies=3).for_output(torch.zeros(2, 7, 4))


@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k", True),
        ("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_v", True),
        ("lora_unet_down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k", True),
        ("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_q", False),
        ("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_out_0", False),
        ("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_k", False),
    ],
)
def test_only_cross_attention_keys_and_values_get_the_text_mask(key, text):
    layer = _lora_layer(4, 4)
    data = RegionalLoRAData([torch.ones(1, 1, 2, 2)])

    masked = mask_model_patch(
        ModelPatchRaw({key: layer}), prefix="lora_unet_", name="x", mask_for_key=data.mask_for_key(0)
    )

    assert masked.layers[key].mask is (data.text_masks[0] if text else data.spatial_masks[0])


def test_layers_without_an_image_position_are_left_out_and_the_cached_patch_is_unchanged():
    keys = [
        "lora_unet_time_embedding_linear_1",
        "lora_unet_down_blocks_0_resnets_0_time_emb_proj",
        "lora_unet_down_blocks.0.resnets.0.time_emb_proj",
        "lora_unet_add_embedding_linear_2",
        "lora_te1_text_model_encoder_layers_0_mlp_fc1",
        "lora_unet_mid_block_resnets_0_conv1",
    ]
    patch = ModelPatchRaw({key: _lora_layer(4, 4) for key in keys})
    layers = dict(patch.layers)

    data = RegionalLoRAData([torch.ones(1, 1, 2, 2)])

    masked = mask_model_patch(patch, prefix="lora_unet_", name="x", mask_for_key=data.mask_for_key(0))

    assert list(masked.layers) == ["lora_unet_mid_block_resnets_0_conv1"]
    assert patch.layers == layers


def _conv_layer(kind: str) -> LoRALayer | DoRALayer:
    up, down = _random(6, 2, 1, 1, seed=1), _random(2, 4, 3, 3, seed=2)
    if kind == "lora":
        return LoRALayer(up=up, mid=None, down=down, alpha=1.0, bias=None)
    if kind == "bias":
        bias = torch.sparse_coo_tensor(torch.tensor([[0, 3]]), torch.tensor([0.5, -1.0]), (6,))
        return LoRALayer(up=up, mid=None, down=down, alpha=None, bias=bias)
    if kind == "mid":
        return LoRALayer(
            up=up, mid=_random(2, 2, 3, 3, seed=3), down=_random(2, 4, 1, 1, seed=2), alpha=None, bias=None
        )
    return DoRALayer(
        up=_random(6, 2, seed=1),
        down=_random(2, 36, seed=2),
        dora_scale=torch.full((6, 1, 1, 1), 2.0),
        alpha=None,
        bias=None,
        magnitude_is_out_dim=True,
    )


@pytest.mark.parametrize("kind", ["lora", "bias", "mid", "dora"])
@pytest.mark.parametrize("stride", [1, 2])
def test_conv_residual_matches_the_weight_update_inside_the_mask(kind, stride):
    model = _ConvModel(stride=stride)
    layer = _conv_layer(kind)
    input = _random(1, 4, 7, 9, seed=4)
    mask = torch.zeros(1, 1, 7, 9)
    mask[..., :4] = 1
    region = SpatialRegionMask(mask)

    with torch.no_grad():
        plain = model.conv(input)
        model.conv.add_patch(layer, 0.7)
        patched = model.conv(input)
        model.conv.clear_patches()
        model.conv.add_patch(RegionMaskedLayerPatch(layer, region), 0.7)
        regional = model.conv(input)

    weights = region.for_output(plain)
    assert not torch.allclose(plain, patched, atol=1e-2)
    torch.testing.assert_close(regional, plain + (patched - plain) * weights, atol=1e-4, rtol=1e-4)


def test_conv_residual_goes_through_a_replaced_conv_forward():
    """Seamless replaces `_conv_forward`, so the residual must pad the way the module does."""
    model = _ConvModel(padding=1)

    def circular(input, weight, bias):
        return torch.nn.functional.conv2d(torch.nn.functional.pad(input, (1, 1, 1, 1), mode="circular"), weight, bias)

    model.conv._conv_forward = circular
    layer = _conv_layer("lora")
    input = _random(1, 4, 6, 6, seed=4)

    with torch.no_grad():
        model.conv.add_patch(layer, 1.0)
        patched = model.conv(input)
        model.conv.clear_patches()
        model.conv.add_patch(RegionMaskedLayerPatch(layer, SpatialRegionMask(torch.ones(1, 1, 6, 6))), 1.0)
        regional = model.conv(input)

    torch.testing.assert_close(regional, patched, atol=1e-4, rtol=1e-4)


def test_a_masked_conv_forward_leaves_the_tensors_of_the_cached_layer_alone() -> None:
    """A forward moves and casts its copy. Rebinding the cached layer would keep its copy on the device."""
    model = torch.nn.ModuleDict({"conv": torch.nn.Conv2d(4, 6, 3, padding=1)})
    apply_custom_layers_to_model(model)
    layer = LoRALayer(up=torch.ones(6, 2, 1, 1), mid=None, down=torch.ones(2, 4, 3, 3), alpha=None, bias=None)
    up, down = layer.up, layer.down
    mask = SimpleNamespace(for_output=lambda output: torch.ones_like(output))
    model["conv"].add_patch(RegionMaskedLayerPatch(layer, mask), 1.0)

    with torch.no_grad():
        model.to(torch.float64)
        model["conv"](torch.ones(1, 4, 8, 8, dtype=torch.float64))

    assert layer.up is up and layer.down is down
