"""Native image CFG uses the required prefix caches and preserves the sampling lifecycle."""

from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.sensenova.sampling import denoise
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import SenseNovaConditioningInfo


def _editing_model():
    conditioning = SenseNovaConditioningInfo(
        positive_input_ids=torch.tensor([[1, 11, 13, 13, 12, 2, 11]]),
        image_input_ids=torch.tensor([[11, 13, 13, 12, 11]]),
        unconditional_input_ids=torch.tensor([[1, 11]]),
        reference_embeds=torch.zeros((2, 4)),
        reference_grid_hw=torch.tensor([[2, 4]]),
        image_context_token_id=13,
        image_start_token_id=11,
    )
    layers = {}
    predictions = []
    config = SimpleNamespace(t_eps=0.125, vision_config=SimpleNamespace(max_position_embeddings_vision=128))

    def prefix(branch, length):
        layer = SimpleNamespace(keys=torch.zeros(1, 1, length, 2), values=torch.zeros(1, 1, length, 2))
        layers[branch] = layer
        return SimpleNamespace(branch=branch, layers=[layer]), torch.zeros(1, length, 4)

    def edit_prefix(*, inputs_embeds, indexes, attention_mask, use_cache):
        branch = "positive" if inputs_embeds.shape[1] == 7 else "image"
        cache, hidden = prefix(branch, inputs_embeds.shape[1])
        return SimpleNamespace(past_key_values=cache, last_hidden_state=hidden)

    def text_prefix(input_ids, indexes, mask):
        branch = "positive" if input_ids.shape[1] == 7 else "unconditional"
        return prefix(branch, input_ids.shape[1])

    def predict(embeds, indexes, mask, cache, t, z, tokens, *, t_eps, **kwargs):
        layer = cache.layers[0]
        assert layer.keys.untyped_storage().data_ptr() == layer.flash_k_cache.untyped_storage().data_ptr()
        assert layer.values.untyped_storage().data_ptr() == layer.flash_v_cache.untyped_storage().data_ptr()
        assert layer.keys.shape[2] == layer.flash_prefix_len
        assert layer.values.shape[2] == layer.flash_prefix_len
        assert t_eps == 0.02
        predictions.append((cache.branch, int(indexes[0, 0])))
        return torch.full_like(z, {"positive": 3.0, "image": 2.0, "unconditional": 0.5}[cache.branch])

    embedding = torch.nn.Embedding(32, 4)
    model = SimpleNamespace(
        config=config,
        device=torch.device("meta"),
        img_context_token_id=None,
        img_start_token_id=151670,
        patch_size=16,
        downsample_ratio=0.5,
        concat_time_token_num=0,
        noise_scale=1.0,
        noise_scale_mode="constant",
        noise_scale_max_value=16.0,
        add_noise_scale_embedding=False,
        language_model=SimpleNamespace(get_input_embeddings=lambda: embedding, model=edit_prefix),
        _t2i_prefix_forward=text_prefix,
        _build_t2i_image_indexes=lambda h, w, length, device: torch.full(
            (3, h * w), length, dtype=torch.long, device=device
        ),
        patchify=lambda image, patch, **kwargs: image.reshape(1, -1, 3 * patch**2),
        unpatchify=lambda z, patch, h, w: z.reshape(1, 3, h, w),
        extract_feature=lambda *args, **kwargs: torch.zeros(1, 4),
        fm_modules={"timestep_embedder": lambda t: torch.zeros(t.numel(), 4)},
        _t2i_predict_v=predict,
    )
    return model, conditioning, layers, predictions


def _sample(model, conditioning, **kwargs):
    return denoise(model, conditioning, width=32, height=32, steps=1, seed=42, device=torch.device("cpu"), **kwargs)


def _assert_caches_cleared(layers):
    for layer in layers.values():
        assert layer.keys is None
        assert layer.values is None
        for attribute in ("flash_k_cache", "flash_v_cache", "flash_prefix_len", "flash_total_len"):
            assert not hasattr(layer, attribute)


@pytest.mark.parametrize(
    ("cfg", "image_cfg", "branches", "velocity"),
    [
        (1.0, 1.0, [("positive", 6)], 3.0),
        (4.0, 1.0, [("positive", 6), ("image", 4)], 6.0),
        (4.0, 4.0, [("positive", 6), ("unconditional", 2)], 10.5),
        (4.0, 2.0, [("positive", 6), ("image", 4), ("unconditional", 2)], 7.5),
        (1.0, 2.0, [("positive", 6), ("image", 4), ("unconditional", 2)], 4.5),
    ],
)
def test_editing_cfg_matches_native_guidance(cfg, image_cfg, branches, velocity):
    model, conditioning, layers, predictions = _editing_model()
    previews = []
    actual = _sample(
        model, conditioning, cfg_scale=cfg, img_cfg_scale=image_cfg, step_callback=lambda i, image: previews.append(i)
    )
    noise = torch.randn((1, 3, 32, 32), generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(actual, noise + velocity, rtol=0, atol=0)
    assert predictions == branches
    assert list(layers) == [branch for branch, _ in branches]
    assert previews == [1]
    assert model.img_context_token_id is None
    assert model.img_start_token_id == 151670
    assert model.config.t_eps == 0.125
    _assert_caches_cleared(layers)


def test_text_only_ignores_image_cfg():
    model, conditioning, layers, predictions = _editing_model()
    conditioning = SenseNovaConditioningInfo(conditioning.positive_input_ids, conditioning.unconditional_input_ids)
    actual = _sample(model, conditioning, cfg_scale=4.0, img_cfg_scale=2.0)
    noise = torch.randn((1, 3, 32, 32), generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(actual, noise + 10.5, rtol=0, atol=0)
    assert predictions == [("positive", 7), ("unconditional", 2)]
    _assert_caches_cleared(layers)


@pytest.mark.parametrize("scale", [0.0, float("nan"), float("inf")])
def test_invalid_image_cfg_is_rejected_before_prefix_creation(scale):
    model, conditioning, layers, _ = _editing_model()
    with pytest.raises(ValueError, match="image CFG scale"):
        _sample(model, conditioning, cfg_scale=4.0, img_cfg_scale=scale)
    assert not layers


def test_editing_clears_all_three_caches_on_cancellation():
    model, conditioning, layers, predictions = _editing_model()

    def cancel_after_prediction():
        if predictions:
            raise RuntimeError("Cancelled")

    with pytest.raises(RuntimeError, match="Cancelled"):
        _sample(model, conditioning, cfg_scale=4.0, img_cfg_scale=2.0, check_cancel=cancel_after_prediction)
    assert len(predictions) == 3
    assert len(layers) == 3
    _assert_caches_cleared(layers)


def test_editing_clears_all_caches_on_prediction_error():
    model, conditioning, layers, _ = _editing_model()

    def fail(*args, **kwargs):
        raise RuntimeError("Prediction failed")

    model._t2i_predict_v = fail
    with pytest.raises(RuntimeError, match="Prediction failed"):
        _sample(model, conditioning, cfg_scale=4.0, img_cfg_scale=2.0)
    assert len(layers) == 3
    _assert_caches_cleared(layers)


def test_editing_cancellation_before_buffer_preparation_releases_prefix():
    model, conditioning, layers, predictions = _editing_model()

    def cancel_after_prefix():
        if layers:
            raise RuntimeError("Cancelled")

    with pytest.raises(RuntimeError, match="Cancelled"):
        _sample(model, conditioning, cfg_scale=4.0, img_cfg_scale=2.0, check_cancel=cancel_after_prefix)

    assert list(layers) == ["positive"]
    assert not predictions
    _assert_caches_cleared(layers)


@pytest.mark.parametrize("after_first_cache", [False, True])
def test_editing_cancellation_during_buffer_preparation(after_first_cache):
    model, conditioning, layers, predictions = _editing_model()

    def cancel_during_preparation():
        if len(layers) == 3 and (not after_first_cache or hasattr(layers["positive"], "flash_v_cache")):
            raise RuntimeError("Cancelled")

    with pytest.raises(RuntimeError, match="Cancelled"):
        _sample(model, conditioning, cfg_scale=4.0, img_cfg_scale=2.0, check_cancel=cancel_during_preparation)

    assert len(layers) == 3
    assert not predictions
    _assert_caches_cleared(layers)


def test_editing_clears_caches_on_partial_allocation_failure(monkeypatch):
    model, conditioning, layers, predictions = _editing_model()
    original_new_empty = torch.Tensor.new_empty

    def fail_value_allocation(tensor, *args, **kwargs):
        if "image" in layers and tensor is layers["image"].values:
            layer = layers["image"]
            assert hasattr(layers["positive"], "flash_v_cache")
            assert layer.keys.untyped_storage().data_ptr() == layer.flash_k_cache.untyped_storage().data_ptr()
            raise torch.OutOfMemoryError("Cache allocation failed")
        return original_new_empty(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "new_empty", fail_value_allocation)

    with pytest.raises(torch.OutOfMemoryError, match="Cache allocation failed"):
        _sample(model, conditioning, cfg_scale=4.0, img_cfg_scale=2.0)

    assert len(layers) == 3
    assert not predictions
    _assert_caches_cleared(layers)
