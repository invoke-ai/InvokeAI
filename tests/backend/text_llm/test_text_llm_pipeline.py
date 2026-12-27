"""Tests for the TextLLMPipeline class."""

import importlib
import logging
import queue
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image
from transformers import (
    BatchFeature,
    LlamaConfig,
    LlamaForCausalLM,
    ProcessorMixin,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)

from invokeai.backend import text_llm_pipeline
from invokeai.backend.model_manager.configs.text_llm import TextLLM_Checkpoint_Config, TextLLM_Diffusers_Config
from invokeai.backend.model_manager.load.load_base import LoadedModel, LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, CacheClearResult, ModelCache
from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMCheckpointLoader, TextLLMModelLoader
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.qwen3_5.qwen3_5_vl import build_qwen3_5_vl_processor
from invokeai.backend.text_llm_pipeline import (
    TextLLMPipeline,
    _SeededMultinomialMode,
    load_text_llm_tokenizer_and_processor,
)


def _make_mock_tokenizer(has_chat_template: bool = True) -> MagicMock:
    """Create a mock tokenizer with configurable chat template support."""
    tokenizer = MagicMock()
    if has_chat_template:
        tokenizer.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        tokenizer.apply_chat_template.return_value = "<|system|>You are helpful<|user|>hello<|assistant|>"
    else:
        tokenizer.chat_template = None

    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    tokenizer_output = MagicMock()
    tokenizer_output.__getitem__ = lambda self, key: {"input_ids": input_ids}[key]
    tokenizer_output.to.return_value = tokenizer_output
    tokenizer.return_value = tokenizer_output

    # Token-counting for progress: pretend each accumulated string is N tokens long.
    tokenizer.encode.return_value = [10, 11, 12]
    return tokenizer


def _make_mock_model() -> MagicMock:
    return MagicMock()


class FakeStreamer:
    """Stand-in for TextIteratorStreamer — yields a fixed sequence of text chunks."""

    def __init__(self, chunks: list[str]):
        self._chunks = chunks

    def __iter__(self):
        return iter(self._chunks)


class _TokenStreamer:
    """Minimal streamer that exposes model-generated token ids as text chunks."""

    def __init__(self, *args, **kwargs):
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._skip_prompt = True

    def put(self, value: torch.Tensor) -> None:
        if self._skip_prompt:
            self._skip_prompt = False
            return
        tokens = value.detach().cpu().reshape(-1).tolist()
        self._queue.put(" ".join(str(token) for token in tokens) + " ")

    def end(self) -> None:
        self._queue.put(None)

    def __iter__(self):
        while (chunk := self._queue.get()) is not None:
            yield chunk


class _TokenBatch(dict):
    def to(self, device: torch.device):
        return _TokenBatch({key: value.to(device) for key, value in self.items()})


class _TinyTokenizer:
    chat_template = None

    def __call__(self, prompt: str, return_tensors: str, add_special_tokens: bool = True) -> _TokenBatch:
        return _TokenBatch(input_ids=torch.tensor([[1, 2]], dtype=torch.long))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()


def _make_tiny_model() -> LlamaForCausalLM:
    torch.manual_seed(123)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=None,
        )
    )
    return model.eval()


def _patch_streamer(chunks: list[str] | None = None):
    """Patch TextIteratorStreamer in the pipeline module to return a FakeStreamer."""
    chunks = chunks if chunks is not None else ["A detailed ", "landscape ", "with mountains"]
    return patch(
        "invokeai.backend.text_llm_pipeline.TextIteratorStreamer",
        return_value=FakeStreamer(chunks),
    )


def test_pipeline_uses_chat_template_when_available():
    """Pipeline should use apply_chat_template when the tokenizer supports it."""
    tokenizer = _make_mock_tokenizer(has_chat_template=True)
    model = _make_mock_model()
    pipeline = TextLLMPipeline(model, tokenizer)

    with _patch_streamer():
        pipeline.run(prompt="a cat", device=torch.device("cpu"), dtype=torch.float32)

    tokenizer.apply_chat_template.assert_called_once()
    call_args = tokenizer.apply_chat_template.call_args
    messages = call_args[0][0]
    assert any(m["role"] == "system" for m in messages)
    assert any(m["role"] == "user" and m["content"] == "a cat" for m in messages)


def test_system_role_is_folded_into_user_turn_when_the_template_rejects_it():
    """Some chat templates (notably Gemma) raise "System role not supported"; the pipeline retries with the
    system prompt folded into the user turn instead of failing prompt expansion."""
    tokenizer = _make_mock_tokenizer(has_chat_template=True)

    def apply_chat_template(messages, **kwargs):
        if any(m["role"] == "system" for m in messages):
            raise ValueError("System role not supported")
        return "FORMATTED_PROMPT"

    tokenizer.apply_chat_template.side_effect = apply_chat_template
    pipeline = TextLLMPipeline(_make_mock_model(), tokenizer)

    with _patch_streamer():
        pipeline.run(prompt="a cat", system_prompt="be helpful", device=torch.device("cpu"), dtype=torch.float32)

    assert tokenizer.apply_chat_template.call_count == 2
    retry_messages = tokenizer.apply_chat_template.call_args_list[1].args[0]
    assert all(m["role"] != "system" for m in retry_messages)
    assert "be helpful" in retry_messages[0]["content"]
    assert "a cat" in retry_messages[0]["content"]


def test_pipeline_fallback_without_chat_template():
    """Pipeline should use fallback formatting when no chat template exists."""
    tokenizer = _make_mock_tokenizer(has_chat_template=False)
    model = _make_mock_model()
    pipeline = TextLLMPipeline(model, tokenizer)

    with _patch_streamer():
        pipeline.run(prompt="a cat", system_prompt="Be helpful", device=torch.device("cpu"), dtype=torch.float32)

    tokenizer.apply_chat_template.assert_not_called()
    call_args = tokenizer.call_args[0][0]
    assert "Be helpful" in call_args
    assert "a cat" in call_args
    assert "Assistant:" in call_args


def test_pipeline_no_system_prompt():
    """Pipeline should work without a system prompt."""
    tokenizer = _make_mock_tokenizer(has_chat_template=True)
    model = _make_mock_model()
    pipeline = TextLLMPipeline(model, tokenizer)

    with _patch_streamer():
        pipeline.run(prompt="a dog", system_prompt="", device=torch.device("cpu"), dtype=torch.float32)

    call_args = tokenizer.apply_chat_template.call_args
    messages = call_args[0][0]
    assert not any(m["role"] == "system" for m in messages)
    assert any(m["role"] == "user" and m["content"] == "a dog" for m in messages)


def test_pipeline_passes_generation_params():
    """Pipeline should pass max_new_tokens and sampling params to model.generate, plus a streamer."""
    tokenizer = _make_mock_tokenizer(has_chat_template=True)
    model = _make_mock_model()
    pipeline = TextLLMPipeline(model, tokenizer)

    with _patch_streamer():
        pipeline.run(prompt="test", max_new_tokens=100, device=torch.device("cpu"), dtype=torch.float32)

    generate_kwargs = model.generate.call_args[1]
    assert generate_kwargs["max_new_tokens"] == 100
    assert generate_kwargs["do_sample"] is True
    assert generate_kwargs["temperature"] == 0.7
    assert generate_kwargs["top_p"] == 0.9
    assert "streamer" in generate_kwargs


@pytest.mark.timeout(60)
def test_seeded_multinomial_is_repeatable_despite_concurrent_global_rng_use():
    """Unrelated RNG use must not alter sampling for a controlled seed."""
    probabilities = torch.ones(100)
    global_rng_state = torch.random.get_rng_state()

    with _SeededMultinomialMode(seed=42):
        expected = torch.multinomial(probabilities, num_samples=10, replacement=True)

    assert torch.equal(torch.random.get_rng_state(), global_rng_state)

    worker_errors: list[BaseException] = []

    def _interfere() -> None:
        try:
            torch.multinomial(probabilities, num_samples=10, replacement=True)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the main thread below
            worker_errors.append(exc)

    with _SeededMultinomialMode(seed=42):
        thread = threading.Thread(target=_interfere)
        thread.start()
        # Joining inside the seeded context guarantees the unrelated global RNG
        # use completes before the controlled sample, without a wall-clock
        # deadline that can expire on a loaded CI runner. The generous
        # pytest-timeout marker above bounds a genuine stall.
        thread.join()
        # A failed worker must fail the test: without this, join() returns
        # normally and the assertion below could pass with no interference.
        if worker_errors:
            raise worker_errors[0]
        actual = torch.multinomial(probabilities, num_samples=10, replacement=True)

    assert torch.equal(actual, expected)


def test_seeded_multinomial_generator_advances_and_covers_tensor_method():
    """A seeded context must advance one generator for both multinomial call forms."""
    probabilities = torch.ones(100)

    with _SeededMultinomialMode(seed=42):
        first = torch.multinomial(probabilities, num_samples=100, replacement=True)
        second = probabilities.multinomial(num_samples=100, replacement=True)
    with _SeededMultinomialMode(seed=42):
        method_repeat = probabilities.multinomial(num_samples=100, replacement=True)

    assert not torch.equal(first, second)
    assert torch.equal(first, method_repeat)


def test_seeded_processor_consumes_seed_before_explicit_generator():
    """A sampling call with an explicit generator still consumes the armed seed once."""
    probabilities = torch.ones(100)
    mode = text_llm_pipeline._SeededMultinomialMode(seed=42)
    processor = text_llm_pipeline._SeededMultinomialProcessor(mode)
    processor(torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 100)))

    actual = torch.multinomial(
        probabilities,
        num_samples=100,
        replacement=True,
        generator=torch.Generator().manual_seed(1234),
    )
    with text_llm_pipeline._SeededMultinomialMode(seed=42):
        expected = torch.multinomial(probabilities, num_samples=100, replacement=True)

    assert torch.equal(actual, expected)
    assert not hasattr(text_llm_pipeline._seeded_multinomial_state, "next_mode")


def test_seeded_multinomial_patch_is_idempotent_on_reload():
    """Reloading the module must not stack wrappers around torch.multinomial."""
    original = text_llm_pipeline._original_torch_multinomial
    importlib.reload(text_llm_pipeline)

    assert text_llm_pipeline._original_torch_multinomial is original
    with text_llm_pipeline._SeededMultinomialMode(seed=42):
        samples = torch.multinomial(torch.ones(8), num_samples=4, replacement=True)
    assert samples.shape == (4,)


def test_pipeline_seeds_real_causal_lm_generation_end_to_end():
    """The seed must cover the worker's real generate call, not only direct sampler tests."""
    model = _make_tiny_model()
    tokenizer = _TinyTokenizer()
    pipeline = TextLLMPipeline(model, tokenizer)

    with patch(
        "invokeai.backend.text_llm_pipeline.TextIteratorStreamer",
        _TokenStreamer,
    ):
        torch.manual_seed(1)
        first = pipeline.run("test", max_new_tokens=12, seed=42, device=torch.device("cpu"), dtype=torch.float32)
        torch.rand(100)
        second = pipeline.run("test", max_new_tokens=12, seed=42, device=torch.device("cpu"), dtype=torch.float32)
        third = pipeline.run("test", max_new_tokens=12, seed=43, device=torch.device("cpu"), dtype=torch.float32)

    assert first == second
    assert third != first
    assert len(set(first.split())) > 1


def test_pipeline_seeded_generations_are_isolated_when_concurrent():
    """Concurrent production runs must match isolated runs for each seed."""
    model = _make_tiny_model()
    tokenizer = _TinyTokenizer()

    def _run(seed: int) -> str:
        return TextLLMPipeline(model, tokenizer).run(
            "test", max_new_tokens=8, seed=seed, device=torch.device("cpu"), dtype=torch.float32
        )

    seeds = (42, 1234)
    with patch("invokeai.backend.text_llm_pipeline.TextIteratorStreamer", _TokenStreamer):
        expected = {seed: _run(seed) for seed in seeds}
        barrier = threading.Barrier(len(seeds))
        actual: dict[int, str] = {}
        errors: list[BaseException] = []

        def _run_concurrently(seed: int) -> None:
            try:
                barrier.wait(timeout=5)
                actual[seed] = _run(seed)
            except BaseException as e:  # noqa: BLE001 - surface worker failures below
                errors.append(e)

        threads = [threading.Thread(target=_run_concurrently, args=(seed,), daemon=True) for seed in seeds]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

    assert not errors
    assert all(not thread.is_alive() for thread in threads)
    assert actual == expected


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_seeded_multinomial_is_repeatable_on_mps():
    """MPS uses the CPU generator fallback and returns samples on the MPS device."""
    try:
        torch.mps.empty_cache()
        probabilities = torch.ones(16, device="mps")
        with _SeededMultinomialMode(seed=42):
            first = torch.multinomial(probabilities, num_samples=4, replacement=True)
        with _SeededMultinomialMode(seed=42):
            second = probabilities.multinomial(num_samples=4, replacement=True)
    except RuntimeError as e:
        if "mps backend out of memory" in str(e).lower():
            pytest.skip("MPS does not have enough memory for this test")
        raise
    finally:
        torch.mps.empty_cache()

    assert first.device.type == "mps"
    assert torch.equal(first.cpu(), second.cpu())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_pipeline_seeds_real_causal_lm_generation_on_mps():
    """The production pipeline must use the CPU generator fallback on MPS."""
    model = None
    pipeline = None
    try:
        torch.mps.empty_cache()
        model = _make_tiny_model().to("mps")
        pipeline = TextLLMPipeline(model, _TinyTokenizer())
        with patch("invokeai.backend.text_llm_pipeline.TextIteratorStreamer", _TokenStreamer):
            first = pipeline.run("test", max_new_tokens=4, seed=42, device=torch.device("mps"), dtype=torch.float32)
            second = pipeline.run("test", max_new_tokens=4, seed=42, device=torch.device("mps"), dtype=torch.float32)
    except RuntimeError as e:
        if "mps backend out of memory" in str(e).lower():
            pytest.skip("MPS does not have enough memory for this test")
        raise
    finally:
        del pipeline
        del model
        torch.mps.empty_cache()

    assert first == second


def test_seeded_multinomial_contexts_are_isolated_when_interleaved_on_cpu():
    """Concurrent seeded contexts must retain independent RNG sequences."""
    probabilities = torch.arange(1, 101, dtype=torch.float32)
    seeds = (42, 1234)
    draw_count = 100

    expected: dict[int, list[int]] = {}
    for seed in seeds:
        with _SeededMultinomialMode(seed=seed):
            expected[seed] = [torch.multinomial(probabilities, num_samples=1).item() for _ in range(draw_count)]

    barrier = threading.Barrier(len(seeds))
    actual: dict[int, list[int]] = {}

    def _sample(seed: int) -> None:
        samples: list[int] = []
        with _SeededMultinomialMode(seed=seed):
            for _ in range(draw_count):
                barrier.wait(timeout=5)
                samples.append(torch.multinomial(probabilities, num_samples=1).item())
        actual[seed] = samples

    threads = [threading.Thread(target=_sample, args=(seed,), daemon=True) for seed in seeds]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert all(not thread.is_alive() for thread in threads)
    assert actual == expected


def test_stalled_generation_does_not_block_later_generation(monkeypatch: pytest.MonkeyPatch):
    """A timed-out worker must not own shared state needed by later runs."""
    monkeypatch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 0.05)
    stalled_model = MagicMock()
    release_stalled_model = threading.Event()
    stalled_model.generate.side_effect = lambda **kwargs: release_stalled_model.wait()

    with pytest.raises(RuntimeError, match="Text LLM generation stalled"):
        TextLLMPipeline(stalled_model, _make_mock_tokenizer()).run("test", device=torch.device("cpu"))

    healthy_model = MagicMock()

    def _generate(**kwargs):
        streamer = kwargs["streamer"]
        streamer.put(torch.tensor([[1, 2, 3, 4, 5]]))
        streamer.put(torch.tensor([6]))
        streamer.end()

    healthy_model.generate.side_effect = _generate
    healthy_tokenizer = _make_mock_tokenizer()
    healthy_tokenizer.decode.return_value = "ok"
    try:
        TextLLMPipeline(healthy_model, healthy_tokenizer).run("test", device=torch.device("cpu"))
    finally:
        release_stalled_model.set()

    healthy_model.generate.assert_called_once()


def test_pipeline_returns_joined_streamed_chunks():
    """Pipeline should return the concatenated, stripped streamer output."""
    tokenizer = _make_mock_tokenizer(has_chat_template=True)
    model = _make_mock_model()
    pipeline = TextLLMPipeline(model, tokenizer)

    with _patch_streamer(["  hello ", "world  "]):
        result = pipeline.run(prompt="test", device=torch.device("cpu"), dtype=torch.float32)

    assert result == "hello world"


def test_pipeline_invokes_progress_callback():
    """Pipeline should report generation progress via progress_callback.

    Emissions are throttled, so the callback is not guaranteed to fire once per chunk,
    but it must fire at least once, always report the configured total, and its final
    call must reflect the true accumulated token count.
    """
    tokenizer = _make_mock_tokenizer(has_chat_template=True)
    model = _make_mock_model()
    pipeline = TextLLMPipeline(model, tokenizer)
    calls: list[tuple[int, int]] = []

    with _patch_streamer(["a ", "b ", "c"]):
        pipeline.run(
            prompt="test",
            max_new_tokens=50,
            device=torch.device("cpu"),
            dtype=torch.float32,
            progress_callback=lambda current, total: calls.append((current, total)),
        )

    assert len(calls) >= 1
    assert all(total == 50 for _, total in calls)
    # The mock tokenizer reports 3 tokens for the accumulated text; the final emission
    # must reflect that (clamped to max_new_tokens).
    assert calls[-1] == (3, 50)


def test_pipeline_reraises_generation_error_without_hanging():
    """If model.generate() raises in the worker thread, run() must re-raise it promptly
    rather than deadlock on the streamer.

    Uses the real TextIteratorStreamer (not FakeStreamer) so the test exercises the
    streamer.end()-on-exception path that unblocks the consumer loop. The generous
    STREAM_TIMEOUT means a regression here would hang for two minutes, so the test is
    wrapped in a hard timeout to fail fast instead.
    """
    tokenizer = _make_mock_tokenizer(has_chat_template=True)
    model = _make_mock_model()
    model.generate.side_effect = RuntimeError("CUDA out of memory")
    pipeline = TextLLMPipeline(model, tokenizer)

    result: list[BaseException] = []

    def _run() -> None:
        try:
            pipeline.run(prompt="test", device=torch.device("cpu"), dtype=torch.float32)
        except BaseException as e:  # noqa: BLE001 - capture whatever run() raises
            result.append(e)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=10.0)

    assert not thread.is_alive(), "pipeline.run() deadlocked when generate() raised"
    assert len(result) == 1
    assert isinstance(result[0], RuntimeError)
    assert "CUDA out of memory" in str(result[0])


def test_pipeline_conditions_on_an_image_through_the_processor():
    """The image goes to the processor next to the rendered template, and its pixels reach generate() in
    the model's dtype while the token ids stay integral."""
    tokenizer = _make_mock_tokenizer(has_chat_template=True)
    model = _make_mock_model()
    model.dtype = torch.bfloat16
    processor = MagicMock(
        return_value=BatchFeature(
            {"input_ids": torch.tensor([[1, 2, 3]]), "pixel_values": torch.zeros(1, 3, 4, 4, dtype=torch.float32)}
        )
    )
    image = Image.new("RGB", (8, 8))
    pipeline = TextLLMPipeline(model, tokenizer, processor)

    with _patch_streamer():
        pipeline.run(prompt="she waves", system_prompt="S", device=torch.device("cpu"), image=image)

    messages = tokenizer.apply_chat_template.call_args[0][0]
    assert messages[-1] == {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "she waves"}]}
    assert processor.call_args.kwargs["images"] == [image]
    tokenizer.assert_not_called()
    generate_kwargs = model.generate.call_args.kwargs
    assert generate_kwargs["pixel_values"].dtype == torch.bfloat16
    assert generate_kwargs["input_ids"].dtype == torch.long


@pytest.fixture(scope="module")
def qwen3_5_processor() -> ProcessorMixin:
    """The processor the single-file FLUX.3 prompt upsampler is served with."""
    return build_qwen3_5_vl_processor()


@pytest.mark.parametrize(
    ("size", "sent"),
    [
        ((640, 480), (640, 480)),
        ((4096, 4096), (1024, 1024)),
        # The short side at the budget's scale, sqrt(1024**2 * 2048 / 4096) = 724.08, rounds up to 725; the long side
        # takes the rest of the budget, 1024**2 // 725 = 1446.
        ((2048, 4096), (725, 1446)),
        # sqrt(1024**2 * 151 / 30000) = 72.65 rounds up to 73, and 1024**2 // 73 = 14364: an aspect ratio of 196.8,
        # where rounding both sides down, to 14433 x 72, would cross the processor's limit of 200.
        ((30000, 151), (14364, 73)),
    ],
    ids=["within the budget", "square", "tall", "panorama near the aspect-ratio limit"],
)
def test_an_image_reaches_the_processor_at_one_megapixel_at_most(
    qwen3_5_processor: ProcessorMixin, size: tuple[int, int], sent: tuple[int, int]
) -> None:
    """A vision tower turns pixels into prompt tokens, so a larger image is scaled down, never to an aspect ratio its
    original did not have: a processor that accepts the original has to accept what it is sent."""
    model = _make_mock_model()
    model.dtype = torch.float32
    processor = MagicMock(return_value=BatchFeature({"input_ids": torch.tensor([[1, 2, 3]])}))
    pipeline = TextLLMPipeline(model, _make_mock_tokenizer(has_chat_template=True), processor)

    with _patch_streamer():
        pipeline.run(prompt="a fox", image=Image.new("RGB", size))

    (image,) = processor.call_args.kwargs["images"]
    assert image.size == sent
    # Raises ValueError for an image it refuses.
    qwen3_5_processor.image_processor(images=[image], return_tensors="pt")


def _tiny_qwen3_5_vision_language_model() -> Qwen3_5ForConditionalGeneration:
    """Qwen3.5's vocabulary, image token ids and 16 px patches merged 2 x 2, around layers a few dozen wide."""
    text = Qwen3_5TextConfig(
        vocab_size=248320,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
    )
    vision = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=32,
        num_position_embeddings=16,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
    )
    torch.manual_seed(0)
    config = Qwen3_5Config(text_config=text.to_dict(), vision_config=vision.to_dict(), tie_word_embeddings=True)
    return Qwen3_5ForConditionalGeneration(config).eval()


def test_an_image_reaches_a_qwen3_5_vision_tower_through_the_vendored_processor(
    qwen3_5_processor: ProcessorMixin,
) -> None:
    """The single-file upsampler's text side, as its loader serves it, around a real model: the chat template's image
    placeholder has to expand into as many image tokens as the vision tower returns features, or generate() fails."""
    processor = qwen3_5_processor
    model = _tiny_qwen3_5_vision_language_model()
    grids: list[list[list[int]]] = []
    model.model.visual.register_forward_hook(
        lambda _module, _args, kwargs, _output: grids.append(kwargs["grid_thw"].tolist()), with_kwargs=True
    )
    pipeline = TextLLMPipeline(model, processor.tokenizer, processor)

    result = pipeline.run(
        prompt="a red fox", system_prompt="Write the caption.", max_new_tokens=2, image=Image.new("RGB", (1600, 1200))
    )

    # Scaled to 1182 x 887 for the pixel budget, which the processor rounds to 1184 x 896: 74 x 56 patches of 16 px.
    assert grids == [[[1, 56, 74]]]
    assert isinstance(result, str)


def test_pipeline_refuses_an_image_without_a_processor():
    pipeline = TextLLMPipeline(_make_mock_model(), _make_mock_tokenizer(has_chat_template=True))
    with pytest.raises(ValueError, match="multimodal model"):
        pipeline.run(prompt="a cat", image=Image.new("RGB", (8, 8)))


@pytest.fixture
def text_cache():
    cache = ModelCache(
        execution_device="cpu",
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        shared_cpu_weights=None,
    )
    try:
        yield cache
    finally:
        cache.shutdown()


@pytest.mark.parametrize("with_processor", [False, True])
@pytest.mark.parametrize("admitted", [False, True], ids=["refusal", "copy_failure"])
def test_request_copy_pins_a_warm_entry_and_releases_it_even_when_the_error_is_retained(
    text_cache, qwen3_5_processor, tmp_path, monkeypatch, with_processor, admitted
):
    if with_processor:
        loader_type = TextLLMCheckpointLoader
        config = TextLLM_Checkpoint_Config.model_construct(path="model.safetensors", name="warm-vlm")
        (tmp_path / config.path).touch()
        original = qwen3_5_processor
    else:
        loader_type = TextLLMModelLoader
        config = TextLLM_Diffusers_Config.model_construct(path="folder", name="warm-llm")
        folder = tmp_path / config.path
        folder.mkdir()
        (folder / "tokenizer.json").write_bytes(b"assets")
        original = qwen3_5_processor.tokenizer

    text_cache.put("warm", original)
    record = text_cache.get("warm")
    loader = loader_type(SimpleNamespace(models_path=tmp_path), logging.getLogger(__name__), text_cache)
    monkeypatch.setattr(loader, "_load_and_cache", lambda *_: text_cache.get_with_first_use_claim("warm"))
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _: True)

    def load(submodel):
        return loader.load_model(config, submodel)

    requests = []
    partial_copies = []

    def make_room(cache_bytes, *, host_bytes_needed):
        assert record.is_locked and not record.in_first_use_window
        assert len(record.live_handles) == 1
        assert MODEL_LOAD_LOCK.write_lock_held_by_current_thread()
        requests.append((cache_bytes, host_bytes_needed))
        return CacheClearResult(0, 0, False, ram_headroom_satisfied=admitted)

    def copy_failed(value):
        assert value is original and record.is_locked
        assert MODEL_LOAD_LOCK.write_lock_held_by_current_thread()
        assert not text_cache._lock._is_owned()
        scratch = torch.empty(1)
        partial_copies.append(weakref.ref(scratch))
        raise RuntimeError("copy failed")

    monkeypatch.setattr(text_cache, "make_room", make_room)
    monkeypatch.setattr(text_llm_pipeline, "copy", SimpleNamespace(deepcopy=copy_failed))
    error_type = RuntimeError if admitted else torch.OutOfMemoryError
    message = "copy failed" if admitted else f"'{config.name}'.*host memory"
    with pytest.raises(error_type, match=message) as retained:
        load_text_llm_tokenizer_and_processor(load, with_processor=with_processor)
    assert type(retained.value) is error_type
    assert not record.is_locked and not MODEL_LOAD_LOCK.write_lock_held_by_current_thread()
    assert not record.live_handles
    assert text_cache.evict_unlocked_for_peer(lambda: False) == 1
    assert len(partial_copies) == int(admitted) and all(ref() is None for ref in partial_copies)
    [(cache_bytes, host_bytes)] = requests
    assert cache_bytes == 0
    if with_processor:
        # Vendored Qwen vocabulary plus its measured parser allowance.
        assert 220 * 2**20 < host_bytes < 450 * 2**20
    else:
        assert host_bytes == 450 * 2**20 + len(b"assets")


def test_request_copy_oom_without_a_config_still_reports_the_component(text_cache, qwen3_5_processor, monkeypatch):
    def load(_):
        return LoadedModelWithoutConfig(text_cache.get("bare"), text_cache)

    scratch_refs = []

    def fail_copy(_):
        scratch = torch.empty(1)
        scratch_refs.append(weakref.ref(scratch))
        raise MemoryError("copy exhausted host memory")

    text_cache.put("bare", qwen3_5_processor.tokenizer)
    monkeypatch.setattr(text_llm_pipeline, "copy", SimpleNamespace(deepcopy=fail_copy))
    with pytest.raises(torch.OutOfMemoryError, match="TextLLM tokenizer.*copy exhausted host memory") as retained:
        load_text_llm_tokenizer_and_processor(load, with_processor=False)
    assert type(retained.value) is torch.OutOfMemoryError
    assert isinstance(retained.value.__cause__, MemoryError)
    assert text_cache.evict_unlocked_for_peer(lambda: False) == 1
    assert scratch_refs[0]() is None


def test_cached_tokenizer_and_processor_are_isolated_per_request(qwen3_5_processor: ProcessorMixin, text_cache) -> None:
    """The model cache serves one processor to every request; concurrent requests must not share its tokenizer.

    Padding is switched on and off on a fast tokenizer's Rust backend, which rejects overlapping use with
    "Already borrowed" -- as when one request processes an image (padding on) while another counts progress tokens
    (padding off).
    """
    text_cache.put(SubModelType.Processor.value, qwen3_5_processor)
    text_cache.put(SubModelType.Tokenizer.value, qwen3_5_processor.tokenizer)

    def load(submodel: SubModelType) -> LoadedModel:
        record, claim = text_cache.get_with_first_use_claim(submodel.value)
        return LoadedModel(None, record, text_cache, claim)

    errors: list[Exception] = []
    handed_out: list[object] = []
    barrier = threading.Barrier(4)

    def request(padding: bool) -> None:
        try:
            tokenizer, processor = load_text_llm_tokenizer_and_processor(load, with_processor=True)
            handed_out.append(tokenizer)
            assert processor is not None and processor.tokenizer is tokenizer
            barrier.wait()
            for _ in range(300):
                tokenizer(["a short prompt", "a second, rather longer prompt"], padding=padding)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=request, args=(i % 2 == 0,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len({id(t) for t in handed_out}) == 4
    assert all(t is not qwen3_5_processor.tokenizer for t in handed_out)
    assert load_text_llm_tokenizer_and_processor(load, with_processor=False)[0] is not qwen3_5_processor.tokenizer
