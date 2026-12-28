"""SenseNova native sampling regression tests."""

from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from invokeai.backend.sensenova.sampling import (
    denoise,
    shifted_timesteps,
    validate_image_size,
    validate_vision_image_size,
)
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import SenseNovaConditioningInfo


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (32, 32),
        (512, 512),
        (1024, 1024),
        (2048, 2048),
        (4096, 4096),
        (5440, 3072),
        (7072, 2336),
    ],
)
def test_valid_image_sizes(width, height):
    validate_image_size(width, height)


@pytest.mark.parametrize(
    ("width", "height", "message"),
    [
        (0, 1024, "positive multiples"),
        (-32, 1024, "positive multiples"),
        (1025, 1024, "positive multiples"),
        (4096, 4128, "image area"),
        (8192, 8192, "image area"),
    ],
)
def test_invalid_image_sizes(width, height, message):
    with pytest.raises(ValueError, match=message):
        validate_image_size(width, height)


def test_denoise_rejects_oversized_image_before_sampling():
    model = SimpleNamespace(patch_size=16, downsample_ratio=0.5)
    conditioning = SenseNovaConditioningInfo(
        positive_input_ids=torch.tensor([[1]], dtype=torch.long),
        unconditional_input_ids=torch.tensor([[2]], dtype=torch.long),
    )

    with pytest.raises(ValueError, match="image area"):
        denoise(
            model,
            conditioning,
            width=4096,
            height=4128,
            steps=1,
            cfg_scale=1.0,
            seed=42,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize(
    ("width", "height"),
    [(2048, 32), (32, 2048)],
)
def test_vision_image_size_accepts_position_limit(width, height):
    model = SimpleNamespace(
        patch_size=16,
        config=SimpleNamespace(
            vision_config=SimpleNamespace(max_position_embeddings_vision=128),
        ),
    )

    validate_vision_image_size(model, width, height)


@pytest.mark.parametrize(
    ("width", "height"),
    [(2080, 32), (32, 2080)],
)
def test_denoise_rejects_vision_position_overflow(width, height):
    model = SimpleNamespace(
        patch_size=16,
        downsample_ratio=0.5,
        config=SimpleNamespace(
            vision_config=SimpleNamespace(max_position_embeddings_vision=128),
        ),
    )
    conditioning = SenseNovaConditioningInfo(
        positive_input_ids=torch.tensor([[1]], dtype=torch.long),
        unconditional_input_ids=torch.tensor([[2]], dtype=torch.long),
    )

    with pytest.raises(ValueError, match="2,048 pixels per side"):
        denoise(
            model,
            conditioning,
            width=width,
            height=height,
            steps=1,
            cfg_scale=1.0,
            seed=42,
            device=torch.device("cpu"),
        )


def test_invocation_rejects_oversized_image_before_loading_model():
    from unittest.mock import MagicMock

    from invokeai.app.invocations.model import ModelIdentifierField
    from invokeai.app.invocations.sensenova.sensenova import SenseNovaConditioningField, SenseNovaDenoiseInvocation
    from invokeai.app.services.shared.invocation_context import InvocationContext
    from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType

    model = ModelIdentifierField(
        key="sensenova",
        hash="test-hash",
        name="SenseNova",
        base=BaseModelType.SenseNova,
        type=ModelType.Main,
    )
    conditioning = SenseNovaConditioningField(
        conditioning_name="saved-conditioning",
        model=model,
        prompt="A lake",
    )
    invocation = SenseNovaDenoiseInvocation(
        id="denoise",
        model=model,
        conditioning=conditioning,
        width=4096,
        height=4128,
    )
    context = MagicMock(spec=InvocationContext)

    with pytest.raises(ValueError, match="image area"):
        invocation.invoke(context)

    assert not context.mock_calls


def test_unshifted_timesteps():
    actual = shifted_timesteps(4, 1.0, torch.device("cpu"))

    torch.testing.assert_close(
        actual,
        torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]),
    )


def test_shifted_timesteps_match_reference_schedule():
    actual = shifted_timesteps(4, 3.0, torch.device("cpu"))

    torch.testing.assert_close(
        actual,
        torch.tensor([0.0, 0.1, 0.25, 0.5, 1.0]),
    )


@pytest.mark.parametrize("shift", [0.1, 10.0])
def test_timestep_shift_boundaries(shift):
    timesteps = shifted_timesteps(4, shift, torch.device("cpu"))

    assert torch.isfinite(timesteps).all()
    assert timesteps[0].item() == pytest.approx(0.0, abs=1e-6)
    assert timesteps[-1].item() == 1.0
    assert torch.all(timesteps[1:] > timesteps[:-1])


@pytest.mark.parametrize("shift", [0.0, -1.0, 0.09, 10.01, 1e-9, 1e39, float("nan"), float("inf")])
def test_invalid_timestep_shift_is_rejected(shift):
    with pytest.raises(ValueError, match="finite and between"):
        shifted_timesteps(4, shift, torch.device("cpu"))


@pytest.mark.parametrize(
    ("shift", "valid"),
    [
        (0.1, True),
        (3.0, True),
        (10.0, True),
        (0.09, False),
        (10.01, False),
        (float("nan"), False),
        (float("inf"), False),
    ],
)
def test_invocation_timestep_shift_bounds(shift, valid):
    from invokeai.app.invocations.model import ModelIdentifierField
    from invokeai.app.invocations.sensenova.sensenova import SenseNovaConditioningField, SenseNovaDenoiseInvocation
    from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType

    model = ModelIdentifierField(
        key="sensenova",
        hash="test-hash",
        name="SenseNova",
        base=BaseModelType.SenseNova,
        type=ModelType.Main,
    )
    conditioning = SenseNovaConditioningField(conditioning_name="saved-conditioning", model=model, prompt="A lake")

    if valid:
        invocation = SenseNovaDenoiseInvocation(
            id="denoise", model=model, conditioning=conditioning, timestep_shift=shift
        )
        assert invocation.timestep_shift == shift
    else:
        with pytest.raises(ValidationError, match="timestep_shift"):
            SenseNovaDenoiseInvocation(id="denoise", model=model, conditioning=conditioning, timestep_shift=shift)


def test_zero_steps_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        shifted_timesteps(0, 3.0, torch.device("cpu"))


def test_conditioning_preserves_integer_token_ids():
    conditioning = SenseNovaConditioningInfo(
        positive_input_ids=torch.tensor([[1, 2, 3]], dtype=torch.long),
        unconditional_input_ids=torch.tensor([[4, 5]], dtype=torch.long),
    )

    conditioning.to(device=torch.device("cpu"), dtype=torch.bfloat16)

    assert conditioning.positive_input_ids.dtype == torch.long
    assert conditioning.unconditional_input_ids.dtype == torch.long
    assert conditioning.positive_input_ids.tolist() == [[1, 2, 3]]
    assert conditioning.unconditional_input_ids.tolist() == [[4, 5]]


def test_rgb_conversion_matches_reference_rounding():
    from invokeai.app.invocations.sensenova.sensenova import rgb_tensor_to_image

    pixels = torch.tensor([[[[1.0, -1.0]], [[0.0, 1.0]], [[-1.0, 0.0]]]])

    image = rgb_tensor_to_image(pixels)

    assert image.mode == "RGB"
    assert image.size == (2, 1)
    assert image.getpixel((0, 0)) == (255, 128, 0)
    assert image.getpixel((1, 0)) == (0, 255, 128)


def test_rgb_conversion_clamps_out_of_range_values():
    from invokeai.app.invocations.sensenova.sensenova import rgb_tensor_to_image

    pixels = torch.tensor([[[[-2.0]], [[2.0]], [[0.0]]]])

    image = rgb_tensor_to_image(pixels)

    assert image.getpixel((0, 0)) == (0, 255, 128)


def test_rgb_conversion_rejects_non_rgb_latents():
    from invokeai.app.invocations.sensenova.sensenova import rgb_tensor_to_image

    with pytest.raises(ValueError, match="single RGB tensor"):
        rgb_tensor_to_image(torch.zeros(1, 16, 8, 8))


@pytest.mark.parametrize(
    ("cfg_scale", "cancel"),
    [(1.0, False), (4.0, False), (4.0, True)],
)
def test_denoise_uses_execution_device_and_preserves_model_config(cfg_scale, cancel):
    device = torch.device("cpu")
    config = SimpleNamespace(
        t_eps=0.125,
        vision_config=SimpleNamespace(max_position_embeddings_vision=128),
    )
    cache_layers = []
    predictions = []

    def prefix(input_ids, indexes, mask):
        assert input_ids.device == device
        assert indexes.device == device
        assert config.t_eps == 0.125

        layer = SimpleNamespace(
            keys=torch.zeros(1, 1, input_ids.shape[1], 2),
            values=torch.zeros(1, 1, input_ids.shape[1], 2),
        )
        cache_layers.append(layer)

        return (
            SimpleNamespace(layers=[layer]),
            torch.zeros(1, input_ids.shape[1], 4),
        )

    def predict(embeds, indexes, mask, cache, t, z, tokens, *, t_eps, **kwargs):
        assert embeds.device == device
        assert indexes.device == device
        assert config.t_eps == 0.125
        assert t_eps == 0.02
        layer = cache.layers[0]
        assert layer.flash_k_cache is not None
        assert layer.keys.untyped_storage().data_ptr() == layer.flash_k_cache.untyped_storage().data_ptr()
        assert layer.values.untyped_storage().data_ptr() == layer.flash_v_cache.untyped_storage().data_ptr()

        predictions.append(t_eps)
        return torch.zeros_like(z)

    def patchify(image, patch, **kwargs):
        return image.reshape(1, -1, 3 * patch**2)

    model = SimpleNamespace(
        # A model-level device property is not an execution-device contract.
        device=torch.device("meta"),
        config=config,
        patch_size=16,
        downsample_ratio=0.5,
        concat_time_token_num=0,
        noise_scale=1.0,
        noise_scale_mode="constant",
        noise_scale_max_value=16.0,
        add_noise_scale_embedding=False,
        _t2i_prefix_forward=prefix,
        _build_t2i_image_indexes=lambda h, w, length, device: torch.zeros(3, h * w, dtype=torch.long, device=device),
        patchify=patchify,
        unpatchify=lambda z, patch, h, w: z.reshape(1, 3, h, w),
        extract_feature=lambda *args, **kwargs: torch.zeros(1, 4),
        fm_modules={
            "timestep_embedder": lambda t: torch.zeros(t.numel(), 4),
        },
        _t2i_predict_v=predict,
    )

    conditioning = SenseNovaConditioningInfo(
        positive_input_ids=torch.tensor([[1, 2, 3]]),
        unconditional_input_ids=torch.tensor([[4, 5]]),
    )

    def on_step(step, image):
        assert image.device == device
        assert config.t_eps == 0.125

        if cancel:
            raise RuntimeError("Cancelled")

    kwargs = {
        "width": 32,
        "height": 32,
        "steps": 2,
        "cfg_scale": cfg_scale,
        "seed": 42,
        "device": device,
        "step_callback": on_step,
    }

    if cancel:
        with pytest.raises(RuntimeError, match="Cancelled"):
            denoise(model, conditioning, **kwargs)
    else:
        image = denoise(model, conditioning, **kwargs)
        assert image.shape == (1, 3, 32, 32)
        assert image.device == device

    branches = 2 if cfg_scale > 1 else 1

    assert len(cache_layers) == branches
    assert len(predictions) == branches * (1 if cancel else 2)
    assert config.t_eps == 0.125

    for layer in cache_layers:
        assert layer.keys is None
        assert layer.values is None
        assert not hasattr(layer, "flash_k_cache")
        assert not hasattr(layer, "flash_v_cache")
        assert not hasattr(layer, "flash_prefix_len")
        assert not hasattr(layer, "flash_total_len")


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [({}, 8.0), ({"t_eps": 0.02}, 50.0)],
)
def test_velocity_prediction_epsilon_override(kwargs, expected):
    hidden = torch.ones(1, 1, 3)

    model = SimpleNamespace(
        config=SimpleNamespace(t_eps=0.125),
        language_model=SimpleNamespace(model=lambda **kwargs: SimpleNamespace(last_hidden_state=hidden)),
        use_pixel_head=False,
        use_deep_fm_head=False,
        fm_modules={"fm_head": torch.nn.Identity()},
    )

    velocity = NEOChatModel._t2i_predict_v(
        model,
        hidden,
        None,
        None,
        None,
        torch.tensor(1.0),
        torch.zeros_like(hidden),
        1,
        **kwargs,
    )

    torch.testing.assert_close(
        velocity,
        torch.full_like(hidden, expected),
    )
    assert model.config.t_eps == 0.125


@pytest.mark.parametrize(
    ("cfg_scale", "timestep_shift"),
    [(1.0, 1.0), (4.0, 3.0)],
)
def test_denoise_matches_upstream_reference(cfg_scale, timestep_shift, tmp_path):
    """Exercise real prompt conditioning, attention, KV caches and Euler sampling."""
    import json
    from copy import deepcopy

    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    from invokeai.backend.sensenova._vendor.configuration_neo_chat import NEOChatConfig
    from invokeai.backend.sensenova._vendor.utils import SYSTEM_MESSAGE_FOR_GEN
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint
    from invokeai.backend.sensenova.sampling import tokenize_prompt
    from tests.backend.model_manager.load.state_dicts.sensenova_u16_keys import model_config

    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
    alphabet = sorted(ByteLevel.alphabet())
    vocab = {token: index for index, token in enumerate(special_tokens + alphabet)}

    backend_tokenizer = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend_tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend_tokenizer,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        model_max_length=2048,
    )

    declared = deepcopy(model_config)
    declared.update(
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    declared["llm_config"].update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=len(tokenizer),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        max_window_layers=2,
        max_position_embeddings=2048,
        max_position_embeddings_hw=128,
        tie_word_embeddings=False,
    )
    declared["vision_config"].update(
        hidden_size=32,
        llm_hidden_size=64,
        max_position_embeddings_vision=128,
    )

    device = torch.device("cpu")
    config = NEOChatConfig.from_dict(deepcopy(declared))

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(1234)
        model = NEOChatModel(config).float().eval()

    # Both implementations use the same checkpoint values, but run in
    # FP32 to avoid CPU BF16 matmul on unsupported CI hardware.
    weights = {name: tensor.to(dtype=torch.bfloat16).contiguous() for name, tensor in model.state_dict().items()}

    shard_name = "model-00001-of-00001.safetensors"
    save_file(weights, tmp_path / shard_name)

    (tmp_path / "config.json").write_text(json.dumps(declared), encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, shard_name)}),
        encoding="utf-8",
    )

    model.load_state_dict(weights, strict=True)
    del weights

    with torch.random.fork_rng(devices=[]):
        loaded_model = load_sensenova_checkpoint(tmp_path).float()

    prompt = "A red boat on a quiet lake."
    conditioning = tokenize_prompt(tokenizer, prompt, model.template)

    # The upstream prompt builder is the oracle for both text prefixes.
    positive_query = model._build_t2i_query(
        prompt,
        system_message=SYSTEM_MESSAGE_FOR_GEN,
        append_text="<think>\n\n</think>\n\n<img>",
    )
    unconditional_query = model._build_t2i_query(
        "",
        append_text="<img>",
    )

    torch.testing.assert_close(
        conditioning.positive_input_ids,
        tokenizer(positive_query, return_tensors="pt")["input_ids"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        conditioning.unconditional_input_ids,
        tokenizer(unconditional_query, return_tensors="pt")["input_ids"],
        rtol=0,
        atol=0,
    )

    actual = denoise(
        loaded_model,
        conditioning,
        width=96,
        height=64,
        steps=3,
        cfg_scale=cfg_scale,
        timestep_shift=timestep_shift,
        seed=42,
        device=device,
    )

    expected = model.t2i_generate(
        tokenizer,
        prompt,
        image_size=(96, 64),
        num_steps=3,
        cfg_scale=cfg_scale,
        timestep_shift=timestep_shift,
        seed=42,
    )

    assert actual.shape == (1, 3, 64, 96)
    assert actual.dtype == torch.float32
    assert torch.isfinite(actual).all()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
