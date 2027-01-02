"""The additive text-attention bias (`encoder_attention_bias`) through the vendored MOSS-Image transformer and the
denoise loop, on a tiny float32 transformer on the CPU."""

from typing import Any

import pytest
import torch
from torch.nn import functional as F

from invokeai.backend.moss_image import pipeline_moss_image
from invokeai.backend.moss_image.denoise import denoise
from invokeai.backend.moss_image.pipeline_moss_image import MOSSImageTransformer
from invokeai.backend.moss_image.sampling import get_moss_sigmas

HEIGHT, WIDTH = 3, 4
IMAGE_TOKENS = HEIGHT * WIDTH
NUM_LAYERS = 3
TEXT_BLOCKS = 2  # the text refiner has two blocks


@pytest.fixture(scope="module")
def transformer() -> MOSSImageTransformer:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = MOSSImageTransformer(
            dim=64, ffn_dim=96, num_heads=2, num_layers=NUM_LAYERS, text_dim=16, freq_dim=16, latent_channels=8
        )
    return model.eval()


def _inputs(batch: int = 1, length: int = 5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return (
        torch.randn(batch, 8, HEIGHT, WIDTH, generator=generator),
        torch.tensor(500.0),
        torch.randn(batch, length, 16, generator=generator),
    )


@pytest.fixture
def sdpa_masks(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor | None]:
    """The `attn_mask` of every attention call, in order: the text refiner's blocks, then the joint blocks."""
    seen: list[torch.Tensor | None] = []
    real = F.scaled_dot_product_attention

    def spy(*args: Any, **kwargs: Any) -> torch.Tensor:
        seen.append(kwargs.get("attn_mask"))
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline_moss_image.F, "scaled_dot_product_attention", spy)
    return seen


@torch.no_grad()
def test_without_a_bias_no_attention_gets_a_mask(transformer, sdpa_masks) -> None:
    transformer(*_inputs())

    assert len(sdpa_masks) == TEXT_BLOCKS + NUM_LAYERS
    assert all(mask is None for mask in sdpa_masks)


@torch.no_grad()
def test_the_bias_reaches_the_text_refiner_and_every_joint_block(transformer, sdpa_masks) -> None:
    bias = torch.tensor([[0.0, 1.5, -2.0, 0.5, 3.0]])

    transformer(*_inputs(), encoder_attention_bias=bias)

    refiner, joint = sdpa_masks[:TEXT_BLOCKS], sdpa_masks[TEXT_BLOCKS:]
    assert len(joint) == NUM_LAYERS
    for mask in refiner:
        assert mask is not None and torch.equal(mask, bias.reshape(1, 1, 1, 5))
    # The joint sequence is the image first, then the text: zeros for the image, the bias for the text.
    expected_joint = torch.cat([torch.zeros(1, IMAGE_TOKENS), bias], dim=1).reshape(1, 1, 1, IMAGE_TOKENS + 5)
    for mask in joint:
        assert mask is not None and torch.equal(mask, expected_joint)


@torch.no_grad()
def test_skipped_blocks_take_no_attention(transformer, sdpa_masks) -> None:
    transformer(*_inputs(), encoder_attention_bias=torch.ones(1, 5), skip_layers=[1])

    assert len(sdpa_masks) == TEXT_BLOCKS + NUM_LAYERS - 1


@torch.no_grad()
def test_a_zero_bias_leaves_the_output_unchanged_and_a_real_bias_changes_it(transformer) -> None:
    plain = transformer(*_inputs()).sample

    zero = transformer(*_inputs(), encoder_attention_bias=torch.zeros(1, 5)).sample
    biased = transformer(*_inputs(), encoder_attention_bias=torch.tensor([[0.0, 0.0, 2.5, 0.0, 0.0]])).sample

    torch.testing.assert_close(zero, plain, rtol=1e-6, atol=1e-6)
    assert not torch.allclose(biased, plain, atol=1e-4)


@torch.no_grad()
def test_each_place_the_bias_applies_matters(transformer, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dropping the bias in the text refiner, or in the joint blocks, gives a different output than applying both."""
    inputs = _inputs()
    bias = torch.tensor([[0.0, 3.0, -3.0, 0.0, 2.0]])
    both = transformer(*inputs, encoder_attention_bias=bias).sample

    real = F.scaled_dot_product_attention

    def only(keys: int):
        # Keep the mask only on attentions over `keys` keys: the refiner's (5) or the joint blocks' (image + 5).
        def spy(q, k, v, attn_mask=None):
            return real(q, k, v, attn_mask=attn_mask if k.shape[-2] == keys else None)

        return spy

    monkeypatch.setattr(pipeline_moss_image.F, "scaled_dot_product_attention", only(5))
    refiner_only = transformer(*inputs, encoder_attention_bias=bias).sample
    monkeypatch.setattr(pipeline_moss_image.F, "scaled_dot_product_attention", only(IMAGE_TOKENS + 5))
    joint_only = transformer(*inputs, encoder_attention_bias=bias).sample

    assert not torch.allclose(both, refiner_only, atol=1e-4)
    assert not torch.allclose(both, joint_only, atol=1e-4)


@torch.no_grad()
def test_a_batch_with_padding_matches_each_sample_alone(transformer) -> None:
    latents, timestep, text = _inputs(batch=2, length=5)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 0, 1, 1, 0]])  # sample 1 has 3 valid tokens, padding in between and last
    bias = torch.tensor([[0.0, 2.0, -1.0, 0.5, 1.0], [9.0, 99.0, 1.5, -2.5, 77.0]])  # padded entries are ignored

    batched = transformer(latents, timestep, text, encoder_attention_mask=mask, encoder_attention_bias=bias).sample

    for index in range(2):
        valid = mask[index].bool()
        alone = transformer(
            latents[index : index + 1],
            timestep,
            text[index : index + 1, valid],
            encoder_attention_bias=bias[index : index + 1, valid],
        ).sample
        torch.testing.assert_close(batched[index : index + 1], alone, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "bias",
    [
        torch.zeros(1, 4),  # wrong length
        torch.zeros(2, 5),  # wrong batch
        torch.zeros(5),  # missing batch dimension
        torch.zeros(1, 5, dtype=torch.long),  # not a float bias
    ],
)
def test_a_misshaped_or_non_float_bias_is_refused(transformer, bias: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="encoder_attention_bias"):
        transformer(*_inputs(), encoder_attention_bias=bias)


@torch.no_grad()
def test_denoise_gives_each_branch_its_own_bias() -> None:
    torch.manual_seed(0)
    transformer = MOSSImageTransformer(
        dim=64, ffn_dim=96, num_heads=2, num_layers=NUM_LAYERS, text_dim=16, freq_dim=16, latent_channels=128
    ).eval()
    generator = torch.Generator().manual_seed(2)
    positive, negative = torch.randn(1, 5, 16, generator=generator), torch.randn(1, 3, 16, generator=generator)
    positive_bias, negative_bias = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]]), torch.tensor([[-1.0, 0.0, 1.0]])
    calls: list[tuple[int, torch.Tensor | None]] = []

    def log(module, args, kwargs) -> None:
        calls.append((args[2].shape[1], kwargs.get("encoder_attention_bias")))

    handle = transformer.register_forward_pre_hook(log, with_kwargs=True)
    try:
        denoise(
            transformer=transformer,
            latents=torch.randn(1, 128, HEIGHT, WIDTH, generator=generator),
            sigmas=get_moss_sigmas(2),
            positive=positive,
            negative=negative,
            cfg_scale=3.0,
            uncond_skip_layers=[1],
            step_callback=lambda _state: None,
            positive_bias=positive_bias,
            negative_bias=negative_bias,
        )
    finally:
        handle.remove()

    # Per step: the positive forward (5 tokens), then the negative one (3 tokens).
    assert [length for length, _ in calls] == [5, 3] * 2
    for length, bias in calls:
        assert torch.equal(bias, positive_bias if length == 5 else negative_bias)
