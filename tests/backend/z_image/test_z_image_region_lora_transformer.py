"""Region LoRAs on a tiny real `ZImageTransformer2DModel`, run on the CPU."""

import math
from contextlib import nullcontext

import pytest
import torch

from invokeai.backend.fun_controlnet.hooks import install_fun_control
from invokeai.backend.fun_controlnet.z_image import ZImageFunControl, ZImageFunControlVariant
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.lora_conversions.z_image_lora_constants import Z_IMAGE_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.region_mask import SequenceRegionalLoRAs
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import Range
from invokeai.backend.z_image.extensions.regional_prompting_extension import ZImageRegionalPromptingExtension
from invokeai.backend.z_image.region_attention import region_split, write_image_attention
from invokeai.backend.z_image.regional_lora import z_image_token_kind
from invokeai.backend.z_image.text_conditioning import ZImageTextConditioning
from invokeai.backend.z_image.z_image_transformer_patch import patch_transformer_for_regional_prompting
from tests.fixtures.z_image_regional_lora import random_z_image_lora, tiny_z_image_transformer, z_image_linear_names

# A non-square token grid, whose 24 image tokens are padded to 32. The 5 caption tokens are padded to 32 as well.
_GRID = (4, 6)
_IMAGE_LEN = 24
_TEXT_LEN = 5
_LEFT = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0] * 4
_LEFT_PADDED = _LEFT + [0.0] * 8
_TEXT_WEIGHTS = [1.0, 1.0, 0.0, 0.0, 0.5]
_TEXT_PADDED = _TEXT_WEIGHTS + [0.0] * 27


@pytest.fixture(autouse=True)
def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # The regional prompting extension builds its masks on the device it picks.
    monkeypatch.setattr("invokeai.backend.util.devices.TorchDevice.choose_torch_device", lambda: torch.device("cpu"))


def _inputs(caption_seed: int = 2) -> dict[str, object]:
    latents = torch.randn((16, 1, 2 * _GRID[0], 2 * _GRID[1]), generator=torch.Generator().manual_seed(1))
    caption = torch.randn((_TEXT_LEN, 32), generator=torch.Generator().manual_seed(caption_seed))
    return {"x": [latents], "t": torch.tensor([0.3]), "cap_feats": [caption]}


def _forward(transformer: torch.nn.Module, caption_seed: int = 2) -> torch.Tensor:
    with torch.no_grad():
        return transformer(**_inputs(caption_seed))[0][0]


def _patched(transformer: torch.nn.Module, *patches: ModelPatchRaw):
    return LayerPatcher.apply_smart_model_patches(
        model=transformer,
        patches=[(patch, 0.8) for patch in patches],
        prefix=Z_IMAGE_LORA_TRANSFORMER_PREFIX,
        dtype=torch.float32,
        force_sidecar_patching=True,
    )


def _regional(patch: ModelPatchRaw, region: torch.Tensor, text_weights: torch.Tensor | None = None) -> ModelPatchRaw:
    regional_loras = SequenceRegionalLoRAs(
        ["region"], lambda _name: region[None], grid_size=_GRID, token_kind=z_image_token_kind
    )
    if text_weights is None:
        text_weights = regional_loras.text_weights([None], [Range(start=0, end=_TEXT_LEN)])[0]
    regional_loras.set_pass([text_weights])
    return regional_loras.mask_patch(0, patch, prefix=Z_IMAGE_LORA_TRANSFORMER_PREFIX, name="test")


def _left() -> torch.Tensor:
    return torch.tensor(_LEFT).reshape(_GRID)


def _attention_mask(prompts: list[torch.Tensor | None], *lora_masks: torch.Tensor) -> torch.Tensor | None:
    """The regional attention mask of prompts of 2 tokens each, with the given image token masks."""
    conditionings = [
        ZImageTextConditioning(
            prompt_embeds=torch.zeros(2, 32), mask=None if mask is None else mask.reshape(1, 1, _IMAGE_LEN)
        )
        for mask in prompts
    ]
    splits = [split for mask in lora_masks if (split := region_split(mask, 0.0)) is not None]
    return ZImageRegionalPromptingExtension.from_text_conditionings(
        conditionings, _IMAGE_LEN, region_splits=splits
    ).regional_attn_mask


def _column_region(*columns: int) -> torch.Tensor:
    region = torch.zeros(_GRID)
    region[:, list(columns)] = 1.0
    return region


def test_only_the_lora_region_is_split_off_between_three_prompts() -> None:
    thirds = [_column_region(0, 1), _column_region(2, 3), _column_region(4, 5)]

    mask = _attention_mask(thirds, thirds[0])
    without_lora = _attention_mask(thirds)

    inside = thirds[0].flatten().bool()
    image = mask[:_IMAGE_LEN, :_IMAGE_LEN]
    assert torch.equal(image, inside[:, None] == inside[None, :])
    # The two other regions still see each other.
    assert image[2, 4] and image[4, 2]
    # Text and image see each other as the prompt masks say.
    assert torch.equal(mask[_IMAGE_LEN:], without_lora[_IMAGE_LEN:])
    assert torch.equal(mask[:, _IMAGE_LEN:], without_lora[:, _IMAGE_LEN:])
    assert without_lora[:_IMAGE_LEN, :_IMAGE_LEN].all()


def test_without_a_regional_prompt_only_the_image_is_split() -> None:
    region = _column_region(0, 1, 2)
    # A token half covered lies outside.
    region[:, 3] = 0.5

    mask = _attention_mask([None], region)

    inside = _column_region(0, 1, 2).flatten().bool()
    assert torch.equal(mask[:_IMAGE_LEN, :_IMAGE_LEN], inside[:, None] == inside[None, :])
    assert mask[_IMAGE_LEN:].all() and mask[:, _IMAGE_LEN:].all()


@pytest.mark.parametrize("prompts", [[None], [_column_region(0, 1), None]], ids=["global", "regional"])
@pytest.mark.parametrize("start", [1, 2], ids=["by most of them", "by half"])
def test_two_regions_that_overlap_let_their_overlap_see_both(prompts: list[torch.Tensor | None], start: int) -> None:
    left, right = _column_region(0, 1, 2, 3), _column_region(*range(start, start + 4))

    image = _attention_mask(prompts, left, right)[:_IMAGE_LEN, :_IMAGE_LEN]

    column = torch.arange(_IMAGE_LEN) % 6
    in_left, in_right = left.flatten().bool(), right.flatten().bool()
    both, neither = in_left & in_right, ~(in_left | in_right)
    only_left, only_right = in_left & ~both, in_right & ~both
    assert torch.equal(both, (column >= start) & (column < 4))
    assert image[both][:, ~neither].all() and not image[both][:, neither].any()
    assert torch.equal(image[only_left], in_left.expand(int(only_left.sum()), -1))
    assert torch.equal(image[only_right], in_right.expand(int(only_right.sum()), -1))


@pytest.mark.parametrize("sticks_out", [False, True], ids=["inside", "sticking out by a token"])
def test_a_region_mostly_inside_a_larger_one_stays_apart(sticks_out: bool) -> None:
    outer, inner = _column_region(0, 1, 2, 3), _column_region(1, 2)
    if sticks_out:
        inner[0, 4] = 1.0

    image = _attention_mask([None], outer, inner)[:_IMAGE_LEN, :_IMAGE_LEN]

    # The smaller region is one part, also where it leaves the larger one: its border holds, and the larger one's does
    # not cut it.
    part = torch.where(inner.bool(), 2.0, outer).flatten()
    assert torch.equal(image, part[:, None] == part[None, :])


def _brute_force_image_attention(regions: list[torch.Tensor], transition: float) -> torch.Tensor:
    """The pair rule token by token, with the distances searched out by hand."""
    height, width = regions[0].shape
    places = [(row, column) for row in range(height) for column in range(width)]
    rules = []
    for region in regions:
        inside = [bool(region[place] > 0.5) for place in places]
        distance = [
            min(math.dist(place, other) for other, side in zip(places, inside, strict=True) if side != own)
            for place, own in zip(places, inside, strict=True)
        ]
        depth = min(max(d for d, side in zip(distance, inside, strict=True) if side == own) for own in (True, False))
        soft_width = max(1, round(transition * depth)) if transition > 0 else 0
        rules.append((inside, [d <= soft_width for d in distance]))
    tokens = [{index for index, side in enumerate(inside) if side} for inside, _ in rules]
    partners = [[s for s in tokens if r & s and not (len(r) < len(s) and len(r & s) > len(r) / 2)] for r in tokens]

    def sees(i: int, j: int) -> bool:
        return all(
            soft[i] or inside[i] == inside[j] or any(i in s and j in s for s in partners[region])
            for region, (inside, soft) in enumerate(rules)
        )

    return torch.tensor([[sees(i, j) for j in range(len(places))] for i in range(len(places))])


def _shapes(names: str) -> list[torch.Tensor]:
    """Regions on a grid that is not square: a block in a corner, an ellipse that overlaps it, a dot inside the block, a
    bar at the bottom that meets neither the block nor the dot, dots that reach out of the block by a quarter and by half,
    and a twin of the block, shifted by a few columns."""
    rows, columns = torch.meshgrid(torch.arange(12), torch.arange(20), indexing="ij")
    shapes = {
        "block": (rows < 8) & (columns < 11),
        "ellipse": ((rows - 7) / 4.0) ** 2 + ((columns - 12) / 6.0) ** 2 <= 1,
        "dot": (rows >= 2) & (rows < 5) & (columns >= 3) & (columns < 7),
        "bar": (rows >= 10) & (columns < 5),
        "poking": (rows >= 2) & (rows < 5) & (columns >= 8) & (columns < 12),
        "astride": (rows >= 2) & (rows < 5) & (columns >= 9) & (columns < 13),
        "twin": (rows < 8) & (columns >= 3) & (columns < 14),
    }
    return [shapes[name].float() for name in names.split()]


@pytest.mark.parametrize("transition", [0.0, 0.1, 0.3, 0.6, 1.0])
@pytest.mark.parametrize(
    "names",
    ["block ellipse", "block dot", "block bar", "block poking", "block astride", "block twin", "block ellipse dot"],
)
def test_the_image_attention_follows_the_pair_rule(names: str, transition: float) -> None:
    image = torch.zeros((240, 240), dtype=torch.bool)

    write_image_attention(image, [region_split(region, transition) for region in _shapes(names)])

    assert torch.equal(image, _brute_force_image_attention(_shapes(names), transition))


@pytest.mark.parametrize(
    ("transition", "soft_columns"),
    # Depth 20: the half is 20 columns deep. The edges of the image are no border.
    [(0.0, []), (0.01, [19, 20]), (0.1, [18, 19, 20, 21]), (0.2, list(range(16, 24)))],
)
def test_the_soft_border_is_a_share_of_the_depth(transition: float, soft_columns: list[int]) -> None:
    half = torch.zeros(30, 40)
    half[:, :20] = 1.0

    split = region_split(half, transition)

    assert split.sees_both_sides.reshape(30, 40)[0].nonzero().flatten().tolist() == soft_columns


def test_a_small_region_gets_a_narrow_soft_border() -> None:
    # 8 tokens wide, so 4 deep, with far more depth outside: the smaller one counts.
    square = torch.zeros(40, 40)
    square[16:24, 16:24] = 1.0

    row = region_split(square, 0.5).sees_both_sides.reshape(40, 40)[20]

    assert row.nonzero().flatten().tolist() == [14, 15, 16, 17, 22, 23, 24, 25]


def test_the_depth_of_a_large_region_is_that_of_the_rest_of_the_image() -> None:
    region = torch.ones(40, 40)
    region[16:24, 16:24] = 0.0

    row = region_split(region, 0.5).sees_both_sides.reshape(40, 40)[20]

    assert row.nonzero().flatten().tolist() == [14, 15, 16, 17, 22, 23, 24, 25]


# cv2 gives some of these distances a little above the whole number of tokens.
@pytest.mark.parametrize(("transition", "width"), [(0.18, 7), (0.34, 13)])
def test_the_soft_border_is_as_wide_on_both_sides(transition: float, width: int) -> None:
    half = torch.zeros(52, 76)
    half[:, :38] = 1.0

    soft = region_split(half, transition).sees_both_sides.reshape(52, 76)

    assert soft[0].nonzero().flatten().tolist() == list(range(38 - width, 38 + width))
    assert torch.equal(soft, soft[:1].expand(52, -1))


@pytest.mark.parametrize("region", [torch.ones(_GRID), torch.zeros(_GRID), torch.full(_GRID, 0.5)])
def test_a_region_that_holds_all_or_no_tokens_splits_nothing(region: torch.Tensor) -> None:
    assert region_split(region, 0.1) is None


def test_a_token_half_covered_by_two_regions_that_meet_in_it_sees_both() -> None:
    left, right = _column_region(0, 1), _column_region(3, 4, 5)
    left[:, 2] = right[:, 2] = 0.5
    image = torch.zeros((_IMAGE_LEN, _IMAGE_LEN), dtype=torch.bool)

    write_image_attention(image, [region_split(left, 0.1), region_split(right, 0.1)])

    assert image[2::6].all()


@pytest.mark.parametrize("prompts", [[None], [_column_region(0, 1), None]], ids=["global", "regional"])
def test_a_mask_changed_to_fewer_regions_equals_one_built_with_them(prompts: list[torch.Tensor | None]) -> None:
    splits = [region_split(_column_region(0, 1, 2), 0.1), region_split(_column_region(0), 0.0)]
    conditionings = [
        ZImageTextConditioning(
            prompt_embeds=torch.zeros(2, 32), mask=None if mask is None else mask.reshape(1, 1, _IMAGE_LEN)
        )
        for mask in prompts
    ]

    def extension(region_splits: list) -> ZImageRegionalPromptingExtension:
        return ZImageRegionalPromptingExtension.from_text_conditionings(
            conditionings, _IMAGE_LEN, region_splits=region_splits
        )

    changed = extension(splits)
    for remaining in ([splits[0].without_border(), splits[1]], [split.without_border() for split in splits]):
        changed.split_image(remaining)
        fresh = extension(remaining).regional_attn_mask
        if fresh is None:
            assert changed.regional_attn_mask is None
        else:
            assert torch.equal(changed.regional_attn_mask, fresh)


def test_the_unified_sequence_holds_the_padded_image_before_the_padded_caption() -> None:
    """What the masks rely on, read off diffusers: another caption changes the second half of the main layers' input
    only."""
    transformer = tiny_z_image_transformer()
    seen: list[torch.Tensor] = []
    transformer.layers[0].register_forward_pre_hook(lambda _module, args: seen.append(args[0]))

    _forward(transformer, caption_seed=2)
    _forward(transformer, caption_seed=3)

    assert seen[0].shape == (1, 64, 64)
    assert torch.equal(seen[0][0, :32], seen[1][0, :32])
    assert (seen[0][0, 32:37] - seen[1][0, 32:37]).abs().amax(dim=-1).min() > 1e-3
    # The image's own padding repeats one learned token, up to the rounding of the image refiner block.
    padding_spread = (seen[0][0, 24:32] - seen[0][0, 24]).abs().amax()
    assert padding_spread < 1e-5 < 1e-3 < (seen[0][0, 23] - seen[0][0, 24]).abs().amax()


@pytest.mark.parametrize("regional_attention", [False, True])
def test_full_image_region_equals_global_lora_bit_for_bit(regional_attention: bool) -> None:
    transformer = tiny_z_image_transformer()
    lora = random_z_image_lora(transformer, seed=3)
    inputs = _inputs()
    attention_mask = torch.ones(_IMAGE_LEN + _TEXT_LEN, _IMAGE_LEN + _TEXT_LEN, dtype=torch.bool)
    attention_mask[:12, _IMAGE_LEN:] = False

    def forward(patch: ModelPatchRaw | None) -> torch.Tensor:
        regional = (
            patch_transformer_for_regional_prompting(transformer, attention_mask, _IMAGE_LEN, inputs["cap_feats"][0])
            if regional_attention
            else nullcontext()
        )
        with torch.no_grad(), _patched(transformer, *([] if patch is None else [patch])), regional:
            return transformer(**inputs)[0][0]

    plain = forward(None)
    global_output = forward(lora)
    regional_output = forward(_regional(lora, torch.ones(_GRID)))

    assert (global_output - plain).abs().amax() > 1e-2
    assert torch.equal(regional_output, global_output)
    assert torch.equal(forward(None), plain)


def test_empty_region_equals_no_lora() -> None:
    transformer = tiny_z_image_transformer()
    lora = random_z_image_lora(transformer, seed=3)
    plain = _forward(transformer)

    masked = _regional(lora, torch.zeros(_GRID), torch.zeros(_TEXT_LEN))

    assert len(masked.layers) == len(lora.layers)
    with _patched(transformer, masked):
        assert torch.equal(_forward(transformer), plain)


@pytest.mark.parametrize(
    ("name", "tokens_shape", "expected"),
    [
        # The embedders run on (tokens, C), before the streams have a batch axis.
        ("all_x_embedder.2-1", (32,), _LEFT_PADDED),
        ("cap_embedder.1", (32,), _TEXT_PADDED),
        ("noise_refiner.0.attention.to_q", (1, 32), _LEFT_PADDED),
        ("context_refiner.0.feed_forward.w1", (1, 32), _TEXT_PADDED),
        ("layers.0.attention.to_out.0", (1, 64), _LEFT_PADDED + _TEXT_PADDED),
        ("layers.1.feed_forward.w2", (1, 64), _LEFT_PADDED + _TEXT_PADDED),
        ("all_final_layer.2-1.linear", (1, 64), _LEFT_PADDED + _TEXT_PADDED),
    ],
)
def test_residual_is_limited_to_the_region_tokens(
    name: str, tokens_shape: tuple[int, ...], expected: list[float]
) -> None:
    transformer = tiny_z_image_transformer()
    lora = random_z_image_lora(transformer, seed=4, names=[name])
    masked = _regional(lora, _left(), torch.tensor(_TEXT_WEIGHTS))
    module = transformer.get_submodule(name)
    x = torch.randn((*tokens_shape, module.in_features), generator=torch.Generator().manual_seed(2))

    def output(patch: ModelPatchRaw | None) -> torch.Tensor:
        with torch.no_grad(), _patched(transformer, *([] if patch is None else [patch])):
            return module(x)

    plain = output(None)
    plain_residual = output(lora) - plain
    masked_output = output(masked)
    weights = torch.tensor(expected)

    assert plain_residual.abs().amax() > 1e-2
    # Nothing at all reaches the tokens outside the region.
    assert torch.equal(masked_output[..., weights == 0, :], plain[..., weights == 0, :])
    torch.testing.assert_close(masked_output - plain, plain_residual * weights.unsqueeze(-1))


def test_the_streams_of_one_pass_keep_their_own_masks_and_the_next_pass_its_text_weights() -> None:
    """Image and caption are padded to the same length here, so the mask of one would fit the tokens of the other."""
    transformer = tiny_z_image_transformer()
    layouts = {
        "noise_refiner.0.attention.to_q": lambda text: _LEFT_PADDED,
        "context_refiner.0.attention.to_q": lambda text: text + [0.0] * 27,
        "layers.0.attention.to_q": lambda text: _LEFT_PADDED + text + [0.0] * 27,
    }
    lora = random_z_image_lora(transformer, seed=4, names=list(layouts))
    regional_loras = SequenceRegionalLoRAs(
        ["left"], lambda _name: _left()[None], grid_size=_GRID, token_kind=z_image_token_kind
    )
    masked = regional_loras.mask_patch(0, lora, prefix=Z_IMAGE_LORA_TRANSFORMER_PREFIX, name="test")
    x = torch.randn((1, 64, 64), generator=torch.Generator().manual_seed(2))

    def outputs() -> dict[str, torch.Tensor]:
        with torch.no_grad():
            return {
                name: transformer.get_submodule(name)(x[:, : len(tokens(_TEXT_WEIGHTS))])
                for name, tokens in layouts.items()
            }

    plain = outputs()
    with _patched(transformer, lora):
        everywhere = outputs()
    with _patched(transformer, masked):
        for text in (_TEXT_WEIGHTS, [0.0, 0.25, 1.0, 1.0, 0.0]):
            regional_loras.set_pass([torch.tensor(text)])
            for name, output in outputs().items():
                residual = everywhere[name] - plain[name]
                assert residual.abs().amax() > 1e-2
                weights = torch.tensor(layouts[name](text)).unsqueeze(-1)
                torch.testing.assert_close(output - plain[name], residual * weights)


def test_the_modules_of_one_layout_share_a_mask() -> None:
    """Padding and joining the streams costs several operations, for every region LoRA on hundreds of modules."""
    transformer = tiny_z_image_transformer()
    names = ["layers.0.attention.to_q", "layers.1.feed_forward.w2"]
    masked = _regional(random_z_image_lora(transformer, seed=4, names=names), _left())

    masks = [layer.mask.for_output(torch.zeros(1, 64, 64)) for layer in masked.layers.values()]

    assert len(masks) == 2 and masks[0].data_ptr() == masks[1].data_ptr()


def test_padding_belongs_to_a_region_only_if_the_region_covers_the_whole_image() -> None:
    transformer = tiny_z_image_transformer()
    name = "layers.0.attention.to_q"
    lora = random_z_image_lora(transformer, seed=4, names=[name])
    region = torch.ones(_GRID)
    region[3, 5] = 0.0

    masked = _regional(lora, region, torch.ones(_TEXT_LEN)).layers[f"{Z_IMAGE_LORA_TRANSFORMER_PREFIX}{name}"]
    weights = masked.mask.for_output(torch.zeros(1, 64, 64)).flatten().tolist()

    assert weights == region.flatten().tolist() + [0.0] * 8 + [1.0] * _TEXT_LEN + [0.0] * 27


def test_two_regions_add_the_residuals_of_each() -> None:
    transformer = tiny_z_image_transformer()
    module = transformer.get_submodule("layers.0.attention.to_q")
    loras = [random_z_image_lora(transformer, seed=seed, names=["layers.0.attention.to_q"]) for seed in (5, 6)]
    regions = [_left(), 1.0 - _left()]
    masked = [_regional(lora, region, torch.zeros(_TEXT_LEN)) for lora, region in zip(loras, regions, strict=True)]
    x = torch.randn((1, 64, 64), generator=torch.Generator().manual_seed(2))

    def residual(*patches: ModelPatchRaw) -> torch.Tensor:
        with torch.no_grad():
            plain = module(x)
            with _patched(transformer, *patches):
                return module(x) - plain

    effect = residual(*masked).abs().amax()
    assert effect > 1e-2
    torch.testing.assert_close(
        residual(*masked), residual(masked[0]) + residual(masked[1]), rtol=0, atol=float(effect) / 1000
    )


def test_region_loras_and_a_control_work_together() -> None:
    transformer = tiny_z_image_transformer()
    lora = random_z_image_lora(transformer, seed=3)
    control = ZImageFunControl(
        ZImageFunControlVariant("tiny", 16, (0, 1), "plain"), hidden_size=64, num_attention_heads=2
    ).eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        for param in control.parameters():
            torch.nn.init.normal_(param, std=0.1)
    context = torch.randn((1, _IMAGE_LEN, 64), generator=torch.Generator().manual_seed(8))

    def forward(patch: ModelPatchRaw) -> torch.Tensor:
        with install_fun_control(transformer, control, context, scale=1.0), _patched(transformer, patch):
            return _forward(transformer)

    with _patched(transformer, lora):
        without_control = _forward(transformer)
    global_output = forward(lora)

    assert (global_output - without_control).abs().amax() > 1e-2
    assert torch.equal(forward(_regional(lora, torch.ones(_GRID))), global_output)
    assert (forward(_regional(lora, _left())) - global_output).abs().amax() > 1e-2


def test_token_count_mismatch_names_both_lengths() -> None:
    transformer = tiny_z_image_transformer()
    lora = random_z_image_lora(transformer, seed=4, names=["layers.0.attention.to_q"])
    # 33 caption tokens pad to 64, not to the 32 of the forward's caption.
    masked = _regional(lora, torch.ones(_GRID), torch.ones(33))

    with pytest.raises(ValueError, match=r"96 padded tokens.*shape \(1, 64, 64\)"), _patched(transformer, masked):
        _forward(transformer)


def test_every_token_linear_of_the_transformer_is_classified() -> None:
    transformer = tiny_z_image_transformer()

    token_layers = z_image_linear_names(transformer)
    assert all(z_image_token_kind(name) is not None for name in token_layers)
    time_layers = set(z_image_linear_names(transformer, time_layers=True)) - set(token_layers)
    assert time_layers and all(z_image_token_kind(name) is None for name in time_layers)


@pytest.mark.parametrize(
    "key",
    [
        "layers.0.attention_norm1",
        "layers.0.attention.norm_q",
        "layers.0.adaLN_modulation.0",
        "all_final_layer.2-1.adaLN_modulation.1",
        # Keys of the checkpoint's own names, which the transformer does not have.
        "layers.0.attention.qkv",
        "final_layer.linear",
    ],
)
def test_layers_without_a_place_in_the_image_are_left_out(key: str) -> None:
    assert z_image_token_kind(key) is None
