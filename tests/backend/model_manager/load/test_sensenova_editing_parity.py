"""Real miniature-model regression against the native SenseNova editing equations."""

import math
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
    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>", "<img>", "</img>", "<IMG_CONTEXT>"]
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

    # The production reference encoder consumes BF16 pixels; keep the language
    # model and generation head in FP32 for the CPU sampling comparison.
    tower = model.vision_model.bfloat16()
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
        native_features = tower(pixel_values=native_pixels.bfloat16(), grid_hw=native_grids).last_hidden_state
    return features, grids, native_features, native_grids


def test_sequential_reference_encoding_matches_native_batch(reference_features):
    features, grids, native_features, native_grids = reference_features
    assert grids.tolist() == [[32, 32], [32, 40]]
    torch.testing.assert_close(grids, native_grids, rtol=0, atol=0)
    # CPU BF16 convolution can select different kernels for different batch sizes.
    torch.testing.assert_close(features, native_features, rtol=0.02, atol=0.002)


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
