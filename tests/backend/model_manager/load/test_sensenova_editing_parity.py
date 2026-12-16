"""Real miniature-model regression against the native SenseNova editing equations."""

import math
from contextlib import contextmanager, nullcontext
from copy import deepcopy

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import PreTrainedTokenizerFast

from invokeai.backend.sensenova._vendor.configuration_neo_chat import NEOChatConfig
from invokeai.backend.sensenova._vendor.modeling_neo_chat import (
    NEOChatModel,
    clear_flash_kv_cache,
    prepare_flash_kv_cache,
)
from invokeai.backend.sensenova._vendor.modeling_qwen3 import create_block_causal_mask
from invokeai.backend.sensenova._vendor.utils import SYSTEM_MESSAGE_FOR_GEN, load_image_native
from invokeai.backend.sensenova.editing_conditioning import encode_reference_patches, tokenize_edit_prompt
from invokeai.backend.sensenova.reference_images import preprocess_reference_image
from invokeai.backend.sensenova.sampling import denoise
from tests.backend.model_manager.load.state_dicts.sensenova_u16_keys import model_config


@pytest.fixture(scope="module")
def editing_model():
    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>", "<img>", "</img>", "<IMG_CONTEXT>", "<|im_end|>"]
    vocab = {token: index for index, token in enumerate(special_tokens + sorted(ByteLevel.alphabet()))}
    backend = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        additional_special_tokens=special_tokens[4:],
        model_max_length=4096,
    )
    declared = deepcopy(model_config)
    declared.update(bos_token_id=1, eos_token_id=2, pad_token_id=0)
    declared["llm_config"].update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=len(tokenizer),
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        max_window_layers=2,
        max_position_embeddings=4096,
        max_position_embeddings_hw=128,
        tie_word_embeddings=False,
    )
    declared["vision_config"].update(hidden_size=32, llm_hidden_size=64, max_position_embeddings_vision=128)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(1234)
        model = NEOChatModel(NEOChatConfig.from_dict(declared)).float().eval()

    # Keep CPU inference in FP32 for portable numerical parity testing.
    tower = model.vision_model
    model.vision_model = None
    model.language_model.lm_head = None
    return model, tower, tokenizer


@pytest.fixture(scope="module")
def reference_features(editing_model):
    _, tower, _ = editing_model
    images = [Image.new("RGB", (512, 512), (220, 40, 10)), Image.new("RGB", (640, 512), (20, 80, 240))]
    device = torch.device("cpu")
    encoded = []
    for image in images:
        pixels, grid = preprocess_reference_image(image, reference_count=2, max_side=2048)
        encoded.append((encode_reference_patches(tower, pixels, grid, device=device), grid))
    features, grids = (torch.cat(tensors) for tensors in zip(*encoded, strict=True))

    # Upstream it2i_generate concatenates the preprocessed images before
    # running the understanding tower. InvokeAI encodes them sequentially.
    native = [load_image_native(image, min_pixels=512**2, max_pixels=2048**2) for image in images]
    native_pixels, native_grids = (torch.cat(tensors) for tensors in zip(*native, strict=True))
    with torch.no_grad():
        native_features = tower(pixel_values=native_pixels, grid_hw=native_grids).last_hidden_state
    return features, grids, native_features, native_grids


def test_sequential_reference_encoding_matches_native_batch(reference_features):
    features, grids, native_features, native_grids = reference_features
    assert grids.tolist() == [[32, 32], [32, 40]]
    torch.testing.assert_close(grids, native_grids, rtol=0, atol=0)
    torch.testing.assert_close(features, native_features, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(("cfg", "image_cfg"), [(1.0, 1.0), (4.0, 1.0), (4.0, 4.0), (4.0, 2.0), (1.0, 2.0)])
@torch.no_grad()
def test_editing_sampler_matches_native_equations(editing_model, reference_features, cfg, image_cfg):
    model, _, tokenizer = editing_model
    features, grids, _, _ = reference_features
    prompt = "Combine the two images."
    conditioning = tokenize_edit_prompt(tokenizer, prompt, model.template, features, grids)
    device = torch.device("cpu")
    width, height, steps, shift, seed = 96, 64, 2, 3.0, 42
    token_h, token_w = height // 32, width // 32
    image_tokens = token_h * token_w
    grid_hw = torch.tensor([[height // 16, width // 16]])

    # Construct the expected queries using the vendored native prompt builder
    # and the image expansion rules from upstream it2i_generate.
    positive = model._build_t2i_query(
        "Image-1:<image>\nImage-2:<image>\n" + prompt,
        system_message=SYSTEM_MESSAGE_FOR_GEN,
        append_text="<think>\n\n</think>\n\n<img>",
    )
    image_only = model._build_t2i_query("<image><image>", append_text="<img>")
    for grid in grids:
        block = "<img>" + "<IMG_CONTEXT>" * (int(grid.prod().item()) // 4) + "</img>"
        positive = positive.replace("<image>", block, 1)
        image_only = image_only.replace("<image>", block, 1)
    queries = [positive, image_only, model._build_t2i_query("", append_text="<img>")]
    ids = [tokenizer(query, return_tensors="pt")["input_ids"] for query in queries]
    for actual_ids, expected_ids in zip(
        (conditioning.positive_input_ids, conditioning.image_input_ids, conditioning.unconditional_input_ids),
        ids,
        strict=True,
    ):
        torch.testing.assert_close(actual_ids, expected_ids, rtol=0, atol=0)

    # The native spatial index function uses model attributes. Set them only
    # for this test's reference calculation, then restore before calling denoise.
    original_ids = model.img_context_token_id, model.img_start_token_id
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    model.img_start_token_id = tokenizer.convert_tokens_to_ids("<img>")
    prefixes = []
    expected_steps = []
    try:
        for branch, input_ids in enumerate(ids):
            indexes = model.get_thw_indexes(input_ids[0], grids if branch != 2 else None)
            embeds = model.language_model.get_input_embeddings()(input_ids)
            if branch != 2:
                embeds[0, input_ids[0] == model.img_context_token_id] = features.to(embeds.dtype)
            output = model.language_model.model(
                inputs_embeds=embeds,
                indexes=indexes,
                attention_mask={"full_attention": create_block_causal_mask(indexes[0])},
                use_cache=True,
            )
            cache = output.past_key_values
            prefixes.append((cache, model._build_t2i_image_indexes(token_h, token_w, indexes[0].max() + 1, device)))
            prepare_flash_kv_cache(cache, image_tokens, batch_size=1)

        # Independent reference loop for the supported serial, non-think,
        # cfg_norm=none path of the pinned upstream it2i_generate.
        noise_scale = min(
            model.noise_scale * math.sqrt(image_tokens / model.noise_scale_base_image_seq_len),
            model.noise_scale_max_value,
        )
        image = noise_scale * torch.randn(1, 3, height, width, generator=torch.Generator(device).manual_seed(seed))
        timesteps = model._apply_time_schedule(torch.linspace(0.0, 1.0, steps + 1), image_tokens, shift)
        for t, t_next in zip(timesteps[:-1], timesteps[1:], strict=True):
            z = model.patchify(image, 32)
            pixel_input = model.patchify(image, 16, channel_first=True).reshape(-1, 3 * 16**2)
            image_embeds = model.extract_feature(pixel_input, gen_model=True, grid_hw=grid_hw).view(1, image_tokens, -1)
            times = t.expand(image_tokens)
            time_embeds = model.fm_modules["timestep_embedder"](times).view(1, image_tokens, -1)
            noise = torch.full_like(times, noise_scale / model.noise_scale_max_value)
            time_embeds += model.fm_modules["noise_scale_embedder"](noise).view(1, image_tokens, -1)
            velocities = [
                model._t2i_predict_v(
                    image_embeds + time_embeds,
                    indexes,
                    {"full_attention": None},
                    cache,
                    t,
                    z,
                    image_tokens,
                    timestep_embeddings=time_embeds,
                    image_size=(width, height),
                    t_eps=0.02,
                )
                for cache, indexes in prefixes
            ]
            positive_v, image_v, unconditional_v = velocities
            if cfg == image_cfg == 1:
                velocity = positive_v
            elif image_cfg == 1:
                velocity = image_v + cfg * (positive_v - image_v)
            elif cfg == image_cfg:
                velocity = unconditional_v + cfg * (positive_v - unconditional_v)
            else:
                velocity = unconditional_v + cfg * (positive_v - image_v) + image_cfg * (image_v - unconditional_v)
            image = model.unpatchify(model._euler_step(velocity, z, t, t_next), 32, height, width)
            expected_steps.append(image)
    finally:
        for cache, _ in prefixes:
            clear_flash_kv_cache(cache)
        model.img_context_token_id, model.img_start_token_id = original_ids

    actual_steps = []
    original_eps = model.config.t_eps
    actual = denoise(
        model,
        conditioning,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=cfg,
        img_cfg_scale=image_cfg,
        timestep_shift=shift,
        seed=seed,
        device=device,
        step_callback=lambda step, pixels: actual_steps.append((step, pixels)),
    )
    assert actual.shape == (1, 3, height, width)
    assert torch.isfinite(actual).all()
    assert [step for step, _ in actual_steps] == [1, 2]
    for (_, actual_step), expected in zip(actual_steps, expected_steps, strict=True):
        torch.testing.assert_close(actual_step, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual, expected_steps[-1], rtol=1e-5, atol=1e-6)
    assert (model.img_context_token_id, model.img_start_token_id) == original_ids
    assert model.config.t_eps == original_eps
    assert model.vision_model is None


@torch.no_grad()
def test_shared_sampler_preserves_prefixes_and_rng(editing_model):
    from invokeai.backend.sensenova.sampling import (
        _prepare_denoise_cache,
        _release_denoise_cache,
        sample_image_from_prefixes,
        shifted_timesteps,
    )

    model, _, _ = editing_model
    device = torch.device("cpu")

    width = height = 64
    token_h = token_w = 2

    ids = torch.tensor([[1, 7, 8]])
    positions = torch.arange(ids.shape[1])
    zeros = torch.zeros_like(positions)

    cache, hidden = model._t2i_prefix_forward(
        ids,
        torch.stack((positions, zeros, zeros)),
        {"full_attention": create_block_causal_mask(positions)},
    )

    dtype = hidden.dtype

    original_prefixes = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]

    indexes = model._build_t2i_image_indexes(token_h, token_w, ids.shape[1], device=device)

    generator = torch.Generator(device=device).manual_seed(42)
    expected_generator = torch.Generator(device=device).manual_seed(42)

    try:
        _prepare_denoise_cache(cache, token_h * token_w)

        images = []

        for _ in range(2):
            image = sample_image_from_prefixes(
                model,
                width=width,
                height=height,
                timesteps=shifted_timesteps(2, 3.0, device),
                cfg_scale=1.0,
                img_cfg_scale=1.0,
                device=device,
                dtype=dtype,
                generator=generator,
                positive_cache=cache,
                positive_indexes=indexes,
            )

            images.append(image)

            assert image.shape == (1, 3, height, width)
            assert torch.isfinite(image).all()
            assert cache.get_seq_length() == ids.shape[1]

            for layer, (keys, values) in zip(cache.layers, original_prefixes, strict=True):
                torch.testing.assert_close(layer.keys, keys, rtol=0, atol=0)
                torch.testing.assert_close(layer.values, values, rtol=0, atol=0)

            torch.randn(
                (1, 3, height, width),
                device=device,
                dtype=dtype,
                generator=expected_generator,
            )

            assert torch.equal(
                generator.get_state(),
                expected_generator.get_state(),
            )

        assert not torch.equal(images[0], images[1])

    finally:
        _release_denoise_cache(cache)


@pytest.mark.parametrize(
    ("height", "width"),
    [(64, 64), (64, 96), (96, 64)],
)
@torch.no_grad()
def test_generated_image_feedback_matches_native(editing_model, height, width):
    from invokeai.backend.sensenova.editing_conditioning import encode_generated_image

    model, tower, _ = editing_model

    device = torch.device("cpu")
    image = torch.linspace(-1.25, 1.25, 3 * height * width).reshape(1, 3, height, width)

    original = image.clone()

    # Independent reference calculation following upstream interleave_gen.
    raw = image * 0.5 + 0.5
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    normalized = (raw - mean) / std

    patch_size = 16

    patches = torch.stack(
        [
            normalized[0, :, y : y + patch_size, x : x + patch_size].reshape(-1)
            for y in range(0, height, patch_size)
            for x in range(0, width, patch_size)
        ]
    )

    expected_grid = torch.tensor([[height // 16, width // 16]])

    expected = tower(
        pixel_values=patches,
        grid_hw=expected_grid,
        output_hidden_states=False,
        return_dict=True,
    ).last_hidden_state

    actual, grid = encode_generated_image(tower, image, device=device)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grid, expected_grid, rtol=0, atol=0)
    torch.testing.assert_close(image, original, rtol=0, atol=0)

    assert actual.shape == ((height // 32) * (width // 32), 64)
    assert actual.device == device
    assert actual.dtype == torch.float32
    assert grid.dtype == torch.long
    assert model.vision_model is None


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((2, 3, 64, 64), "single RGB"),
        ((1, 4, 64, 64), "single RGB"),
        ((3, 64, 64), "single RGB"),
        ((1, 3, 48, 64), "patch grid"),
        ((1, 3, 0, 64), "patch grid"),
        ((1, 3, 2080, 32), "position limit"),
    ],
)
def test_generated_image_feedback_rejects_invalid_input(editing_model, shape, message):
    from invokeai.backend.sensenova.editing_conditioning import encode_generated_image

    _, tower, _ = editing_model

    with pytest.raises(ValueError, match=message):
        encode_generated_image(
            tower,
            torch.zeros(shape),
            device=torch.device("cpu"),
        )


class _InterleavedScriptedHead(torch.nn.Module):
    """Force deterministic transitions while retaining real model inference."""

    def __init__(self, tokens, vocab_size):
        super().__init__()
        self.tokens = iter(tokens)
        self.vocab_size = vocab_size
        self.calls = 0

    def forward(self, hidden):
        self.calls += 1

        logits = hidden.new_zeros((1, 1, self.vocab_size))
        logits[0, 0, next(self.tokens)] = 1

        return logits


@pytest.mark.parametrize("cfg_scale", [1.0, 4.0])
@pytest.mark.parametrize("revise", [False, True])
@torch.no_grad()
def test_self_correction_interleaves_images(editing_model, cfg_scale, revise, monkeypatch):
    from invokeai.backend.sensenova import interleaved_sampling

    model, tower, tokenizer = editing_model
    backbone = model.language_model.model

    start_id = tokenizer.convert_tokens_to_ids("<img>")
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    tokens = [start_id, 17, start_id] if revise else [start_id, eos_id]

    head = _InterleavedScriptedHead(tokens, len(tokenizer))

    original_index = backbone.current_index
    original_eps = model.config.t_eps

    released = []
    original_release = interleaved_sampling._release_denoise_cache

    def release(cache):
        original_release(cache)

        if cache is not None:
            released.append(cache)

    monkeypatch.setattr(interleaved_sampling, "_release_denoise_cache", release)

    previews = []
    active = set()
    acquisitions = []

    @contextmanager
    def component_scope(name, component):
        assert not active
        active.add(name)
        acquisitions.append(name)
        try:
            yield component
        finally:
            active.remove(name)

    def preview(image, step, pixels):
        assert not active
        previews.append((image, step, pixels.clone()))

    actual = interleaved_sampling.generate_self_corrected_image(
        model,
        lambda _: component_scope("language", head),
        lambda _live, _positive, _image: component_scope("vision", (tower, torch.device("cpu"))),
        tokenizer,
        "A red flower.",
        width=64,
        height=64,
        steps=2,
        cfg_scale=cfg_scale,
        seed=42,
        device=torch.device("cpu"),
        max_images=2,
        max_new_tokens=8,
        step_callback=preview,
    )

    expected_steps = [(1, 1), (1, 2)]

    if revise:
        expected_steps.extend([(2, 1), (2, 2)])

    assert [(image, step) for image, step, _ in previews] == expected_steps

    torch.testing.assert_close(actual, previews[-1][2], rtol=0, atol=0)

    assert actual.shape == (1, 3, 64, 64)
    assert torch.isfinite(actual).all()

    if revise:
        assert not torch.equal(previews[1][2], actual)

    assert not active
    assert acquisitions == ["language", "language", "vision", "language", "language"]

    assert head.calls == len(tokens)
    assert len(released) == (2 if cfg_scale > 1 else 1)

    for cache in released:
        for layer in cache.layers:
            assert layer.keys is None
            assert layer.values is None
            assert not hasattr(layer, "flash_k_cache")
            assert not hasattr(layer, "flash_v_cache")

    assert backbone.current_index == original_index
    assert model.config.t_eps == original_eps
    assert model.vision_model is None
    assert model.language_model.lm_head is None


@pytest.mark.parametrize("stop_reason", ["eos", "token_limit"])
@torch.no_grad()
def test_self_correction_reports_missing_image(editing_model, stop_reason):
    from invokeai.backend.sensenova.interleaved_sampling import (
        generate_self_corrected_image,
    )

    model, tower, tokenizer = editing_model

    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    start_id = tokenizer.convert_tokens_to_ids("<img>")

    tokens = [eos_id] if stop_reason == "eos" else [17, start_id]

    head = _InterleavedScriptedHead(tokens, len(tokenizer))

    expected = (
        "ended text generation before generating the first image"
        if stop_reason == "eos"
        else "exhausted the Critique Token Limit before generating the first image"
    )
    with pytest.raises(RuntimeError, match=expected):
        generate_self_corrected_image(
            model,
            lambda _: nullcontext(head),
            lambda _live, _positive, _image: nullcontext((tower, torch.device("cpu"))),
            tokenizer,
            "A flower.",
            width=64,
            height=64,
            steps=1,
            cfg_scale=1.0,
            seed=42,
            device=torch.device("cpu"),
            max_new_tokens=1,
        )


@torch.no_grad()
def test_self_correction_keeps_last_image_after_token_limit(editing_model):
    from invokeai.backend.sensenova.interleaved_sampling import generate_self_corrected_image

    model, tower, tokenizer = editing_model
    start_id = tokenizer.convert_tokens_to_ids("<img>")
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    head = _InterleavedScriptedHead([start_id, 17, eos_id], len(tokenizer))
    previews = []

    actual = generate_self_corrected_image(
        model,
        lambda _: nullcontext(head),
        lambda _live, _positive, _image: nullcontext((tower, torch.device("cpu"))),
        tokenizer,
        "A flower.",
        width=64,
        height=64,
        steps=1,
        cfg_scale=1.0,
        seed=42,
        device=torch.device("cpu"),
        max_images=2,
        max_new_tokens=1,
        step_callback=lambda image, step, pixels: previews.append((image, step, pixels.clone())),
    )

    assert head.calls == 3
    assert [(image, step) for image, step, _ in previews] == [(1, 1)]
    torch.testing.assert_close(actual, previews[0][2], rtol=0, atol=0)


@torch.no_grad()
def test_self_correction_releases_caches_on_cancellation(editing_model, monkeypatch):
    from invokeai.backend.sensenova import interleaved_sampling

    model, tower, tokenizer = editing_model

    backbone = model.language_model.model
    original_index = backbone.current_index

    start_id = tokenizer.convert_tokens_to_ids("<img>")
    head = _InterleavedScriptedHead([start_id], len(tokenizer))

    prepared = []

    original_prepare = interleaved_sampling._prepare_denoise_cache

    def prepare(cache, *args, **kwargs):
        prepared.append(cache)
        return original_prepare(cache, *args, **kwargs)

    monkeypatch.setattr(interleaved_sampling, "_prepare_denoise_cache", prepare)

    def cancel(image, step, pixels):
        raise RuntimeError("Cancelled")

    with pytest.raises(RuntimeError, match="Cancelled"):
        interleaved_sampling.generate_self_corrected_image(
            model,
            lambda _: nullcontext(head),
            lambda _live, _positive, _image: nullcontext((tower, torch.device("cpu"))),
            tokenizer,
            "A flower.",
            width=64,
            height=64,
            steps=2,
            cfg_scale=4.0,
            seed=42,
            device=torch.device("cpu"),
            step_callback=cancel,
        )

    assert len(prepared) == 2

    for cache in prepared:
        for layer in cache.layers:
            assert layer.keys is None
            assert layer.values is None
            assert not hasattr(layer, "flash_k_cache")
            assert not hasattr(layer, "flash_v_cache")

    assert backbone.current_index == original_index
    assert model.vision_model is None
    assert model.language_model.lm_head is None


@pytest.mark.parametrize(
    ("operation", "expected_component"),
    [
        ("encode_generated_image", "vision"),
        ("append_image_feedback", "language"),
    ],
)
@torch.no_grad()
def test_self_correction_releases_component_on_failure(editing_model, monkeypatch, operation, expected_component):
    from invokeai.backend.sensenova import interleaved_sampling

    model, tower, tokenizer = editing_model

    start_id = tokenizer.convert_tokens_to_ids("<img>")
    head = _InterleavedScriptedHead([start_id], len(tokenizer))

    active = set()
    caches = []

    @contextmanager
    def component_scope(name, component):
        assert not active
        active.add(name)
        try:
            yield component
        finally:
            active.remove(name)

    original_prepare = interleaved_sampling._prepare_denoise_cache

    def prepare(cache, *args, **kwargs):
        assert not active
        caches.append(cache)
        return original_prepare(cache, *args, **kwargs)

    monkeypatch.setattr(interleaved_sampling, "_prepare_denoise_cache", prepare)

    def fail(*args, **kwargs):
        assert active == {expected_component}
        raise RuntimeError("Component failed")

    monkeypatch.setattr(interleaved_sampling, operation, fail)

    with pytest.raises(RuntimeError, match="Component failed"):
        interleaved_sampling.generate_self_corrected_image(
            model,
            lambda _: component_scope("language", head),
            lambda _live, _positive, _image: component_scope("vision", (tower, torch.device("cpu"))),
            tokenizer,
            "A flower.",
            width=64,
            height=64,
            steps=1,
            cfg_scale=4.0,
            seed=42,
            device=torch.device("cpu"),
        )

    assert not active
    assert len(caches) == 2

    for cache in caches:
        for layer in cache.layers:
            assert layer.keys is None
            assert layer.values is None
            assert not hasattr(layer, "flash_k_cache")
            assert not hasattr(layer, "flash_v_cache")

    assert model.vision_model is None
    assert model.language_model.lm_head is None


@pytest.mark.parametrize("cancel_branch", ["positive", "image"])
@pytest.mark.parametrize("query_chunk_size", [2, 512])
@torch.no_grad()
def test_self_correction_cancels_inside_feedback_attention(editing_model, monkeypatch, cancel_branch, query_chunk_size):
    from invokeai.app.services.session_processor.session_processor_common import CanceledException
    from invokeai.backend.sensenova import interleaved_sampling
    from invokeai.backend.sensenova._vendor import modeling_qwen3

    model, tower, tokenizer = editing_model
    backbone = model.language_model.model
    original_index = backbone.current_index
    start_id = tokenizer.convert_tokens_to_ids("<img>")
    head = _InterleavedScriptedHead([start_id, start_id], len(tokenizer))
    active = set()
    caches = []
    feedback_branch = None
    checks = 0
    completed_chunks = 0

    @contextmanager
    def component_scope(name, component):
        assert not active
        active.add(name)
        try:
            yield component
        finally:
            active.remove(name)

    original_prepare = interleaved_sampling._prepare_denoise_cache
    original_append = interleaved_sampling.append_image_feedback
    original_attention = modeling_qwen3.eager_attention_forward

    def prepare(cache, *args, **kwargs):
        caches.append(cache)
        return original_prepare(cache, *args, **kwargs)

    def append(backbone, language_head, *args, **kwargs):
        nonlocal feedback_branch
        feedback_branch = "image" if language_head is None else "positive"
        try:
            return original_append(backbone, language_head, *args, query_chunk_size=query_chunk_size, **kwargs)
        finally:
            feedback_branch = None

    def attention(*args, **kwargs):
        nonlocal completed_chunks
        result = original_attention(*args, **kwargs)
        if feedback_branch == cancel_branch and "sensenova_feedback_query_chunk_size" not in kwargs:
            completed_chunks += 1
        return result

    def cancel():
        nonlocal checks
        if feedback_branch == cancel_branch:
            checks += 1
            if checks == 2:
                assert completed_chunks == 1
                raise CanceledException

    monkeypatch.setattr(interleaved_sampling, "_prepare_denoise_cache", prepare)
    monkeypatch.setattr(interleaved_sampling, "append_image_feedback", append)
    monkeypatch.setattr(modeling_qwen3, "eager_attention_forward", attention)

    with pytest.raises(CanceledException):
        interleaved_sampling.generate_self_corrected_image(
            model,
            lambda _: component_scope("language", head),
            lambda _live, _positive, _image: component_scope("vision", (tower, torch.device("cpu"))),
            tokenizer,
            "A flower.",
            width=64,
            height=64,
            steps=1,
            cfg_scale=4.0,
            seed=42,
            device=torch.device("cpu"),
            check_cancel=cancel,
        )

    assert checks == 2
    assert completed_chunks == 1
    assert not active
    assert feedback_branch is None
    assert len(caches) == 2
    for cache in caches:
        for layer in cache.layers:
            assert layer.keys is None
            assert layer.values is None
            assert not hasattr(layer, "flash_k_cache")
            assert not hasattr(layer, "flash_v_cache")
    assert backbone.current_index == original_index
    assert model.vision_model is None
    assert model.language_model.lm_head is None


@pytest.mark.parametrize("cfg_scale", [1.0, 4.0])
def test_interleaved_prefix_tokenization(editing_model, cfg_scale):
    from invokeai.backend.sensenova._vendor.utils import SYSTEM_MESSAGE_FOR_GEN
    from invokeai.backend.sensenova.interleaved_sampling import (
        tokenize_interleaved_prefixes,
    )

    model, _, tokenizer = editing_model
    prompt = "A red flower."

    positive_ids, image_ids = tokenize_interleaved_prefixes(
        model,
        tokenizer,
        prompt,
        cfg_scale=cfg_scale,
    )

    expected = tokenizer(
        model._build_t2i_query(
            prompt,
            system_message=SYSTEM_MESSAGE_FOR_GEN,
            append_text="<think>\n\n</think>\n\n",
        ),
        return_tensors="pt",
    )["input_ids"]

    torch.testing.assert_close(positive_ids, expected)

    assert positive_ids.device.type == "cpu"
    assert positive_ids.dtype == torch.long

    if cfg_scale == 1:
        assert image_ids is None
    else:
        expected = tokenizer(
            model._build_t2i_query(""),
            return_tensors="pt",
        )["input_ids"]

        torch.testing.assert_close(image_ids, expected)
        assert image_ids.device.type == "cpu"


@pytest.mark.parametrize("prompt", ["<image>", "<img>", "</img>", "<IMG_CONTEXT>"])
def test_interleaved_prefix_rejects_image_markers(editing_model, prompt):
    from invokeai.backend.sensenova.interleaved_sampling import (
        tokenize_interleaved_prefixes,
    )

    model, _, tokenizer = editing_model

    with pytest.raises(ValueError, match="text-only prompt"):
        tokenize_interleaved_prefixes(
            model,
            tokenizer,
            prompt,
            cfg_scale=4.0,
        )
