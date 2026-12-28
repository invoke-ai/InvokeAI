from contextlib import contextmanager, nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from invokeai.app.invocations.text_encoder.compel import (
    CompelInvocation,
    SDXLCompelPromptInvocation,
    SDXLPromptInvocationBase,
)
from invokeai.app.services.model_records import UnknownModelException
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.load.model_cache.memory_manager import CacheClearResult
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, ModelCache
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.textual_inversion import TextualInversionModelRaw


class FakeClipTextEncoder(torch.nn.Module):
    def __init__(self, effective_device: torch.device):
        super().__init__()
        self.register_parameter("cpu_param", torch.nn.Parameter(torch.ones(1)))
        self.register_buffer("active_buffer", torch.ones(1, device=effective_device))
        self.dtype = torch.float32

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")


class FakeTokenizer:
    pass


class FakeLoadedModel:
    def __init__(self, model, config=None, compute_device=torch.device("cpu")):
        self._model = model
        self.config = config
        self._compute_device = compute_device

    @property
    def compute_device(self) -> torch.device:
        return self._compute_device

    @property
    def model(self):
        return self._model

    @contextmanager
    def model_on_device(self, working_mem_bytes=None):
        yield (None, self._model)

    def temporary_host_allocation(self, estimate):
        pytest.fail("No textual inversion was requested")


class FakeCompel:
    last_init_device: torch.device | None = None

    def __init__(self, *args, device: torch.device, **kwargs):
        del args, kwargs
        FakeCompel.last_init_device = device
        self.conditioning_provider = SimpleNamespace(
            get_pooled_embeddings=lambda prompts: torch.ones((len(prompts), 4), dtype=torch.float32)
        )

    @staticmethod
    def parse_prompt_string(prompt: str) -> str:
        return prompt

    def build_conditioning_tensor_for_conjunction(self, conjunction: str):
        del conjunction
        return torch.ones((1, 4, 4), dtype=torch.float32), {}


@pytest.mark.parametrize("base", [BaseModelType.StableDiffusion1, BaseModelType.StableDiffusionXL])
@pytest.mark.parametrize("admitted", [False, True])
@pytest.mark.timeout(20)
def test_compel_pins_textual_inversions_by_key_and_name_until_conditioning_finishes(monkeypatch, base, admitted):
    tokenizer = CLIPTokenizer(vocab={"<|startoftext|>": 0, "<|endoftext|>": 1}, merges=[])
    sdxl = base == BaseModelType.StableDiffusionXL
    rows = 8 if sdxl else len(tokenizer)
    dtype = torch.float16 if sdxl else torch.float32
    encoder = CLIPTextModel(
        CLIPTextConfig(
            vocab_size=rows,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=1,
        )
    ).to(dtype=dtype)
    config = SimpleNamespace(base=base, format=ModelFormat.Diffusers)
    clip = SimpleNamespace(text_encoder="encoder", tokenizer="tokenizer", loras=[], skipped_layers=0)
    cache = ModelCache(
        execution_device="cpu",
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        max_ram_cache_size_gb=1,
        shared_cpu_weights=None,
    )

    def loaded(key):
        record, claim = cache.get_with_first_use_claim(key)
        return LoadedModel(config, record, cache, first_use_claim=claim)

    def load(key):
        if key == "tokenizer":
            return FakeLoadedModel(tokenizer)
        if key in ("encoder", "by-key"):
            return loaded(key)
        raise UnknownModelException(key)

    def load_by_attrs(**attrs):
        if attrs == {"name": "by-name", "base": base, "type": ModelType.TextualInversion}:
            return loaded("by-name")
        raise UnknownModelException(attrs)

    class CheckingCompel(FakeCompel):
        def __init__(self, tokenizer, **kwargs):
            super().__init__(**kwargs)
            self.ids = tokenizer.convert_tokens_to_ids(["<by-key>", "<by-name>"])

        def build_conditioning_tensor_for_conjunction(self, conjunction):
            weights = encoder.get_input_embeddings().weight
            torch.testing.assert_close(weights[self.ids], torch.arange(16, dtype=dtype).reshape(2, 8))
            assert cache.locks_held() == 3
            assert not MODEL_LOAD_LOCK.write_lock_held_by_current_thread()
            if sdxl:
                raise RuntimeError("conditioning failed")
            return super().build_conditioning_tensor_for_conjunction(conjunction)

    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.Compel", CheckingCompel)
    context = MagicMock()
    context.models.load.side_effect = load
    context.models.load_by_attrs.side_effect = load_by_attrs
    context.config.get.return_value.log_tokenization = False
    context.conditioning.save.return_value = "conditioning"
    prompt = "<by-key> <missing> <by-name>"
    requests = []

    def make_room(cache_bytes, *, host_bytes_needed):
        assert MODEL_LOAD_LOCK.write_lock_held_by_current_thread()
        requests.append((cache_bytes, host_bytes_needed))
        return CacheClearResult(0, 0, False, ram_headroom_satisfied=admitted)

    def invoke():
        if base == BaseModelType.StableDiffusion1:
            CompelInvocation.model_construct(prompt=prompt, clip=clip).invoke(context)
        else:
            SDXLPromptInvocationBase().run_clip_compel(context, clip, prompt, True, "lora_te2_", False, [])

    try:
        cache.put("encoder", encoder, prefetch=True)
        for i, key in enumerate(("by-key", "by-name")):
            ti = TextualInversionModelRaw()
            ti.embedding = torch.arange(i * 8, i * 8 + 8, dtype=torch.float32).reshape(1, 8)
            cache.put(key, ti, prefetch=True)

        monkeypatch.setattr(cache.memory_manager, "host_admission_applies", lambda: True)
        monkeypatch.setattr(cache, "make_room", make_room)
        if not admitted:
            monkeypatch.setattr(CLIPTokenizer, "__getstate__", lambda _: pytest.fail("copied before admission"))
            with pytest.raises(torch.OutOfMemoryError, match="textual inversion.*host memory"):
                invoke()
            assert encoder.get_input_embeddings().weight.shape == (rows, 8)
        elif sdxl:
            with pytest.raises(RuntimeError, match="conditioning failed"):
                invoke()
        else:
            invoke()
        # The initial padding (2 to 8) and the expanded table (8 to 16) can overlap.
        new_rows = 16 if sdxl else 8 + 16
        assert requests == [(0, 130 * 2**20 + new_rows * 8 * dtype.itemsize)]
        assert cache.locks_held() == 0
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("encoder_type", "lora_prefix"),
    [(CLIPTextModel, "lora_te1_"), (CLIPTextModelWithProjection, "lora_te2_")],
)
@torch.no_grad()
def test_sdxl_conditioning_applies_lora_and_clip_skip_then_restores_encoder(encoder_type, lora_prefix):
    tokenizer = CLIPTokenizer(
        vocab={"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2}, merges=[], model_max_length=3
    )
    config = CLIPTextConfig(
        vocab_size=len(tokenizer),
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        encoder = encoder_type(config).eval()
    projected = isinstance(encoder, CLIPTextModelWithProjection)
    reference = deepcopy(encoder.text_model if projected else encoder)
    apply_custom_layers_to_model(encoder)
    ids = tokenizer("a", return_tensors="pt").input_ids
    original = encoder(ids).last_hidden_state

    # This rank-one update changes only the first input column of the first MLP.
    layer = LoRALayer(up=torch.ones(16, 1), mid=None, down=torch.eye(1, 8), alpha=None, bias=None)
    patch = ModelPatchRaw({f"{lora_prefix}text_model_encoder_layers_0_mlp_fc1": layer})
    clip = SimpleNamespace(
        text_encoder="encoder",
        tokenizer="tokenizer",
        loras=[SimpleNamespace(lora="lora", weight=0.5)],
        skipped_layers=1,
    )
    context = MagicMock()
    context.config.get.return_value.log_tokenization = False
    context.models.load.side_effect = {
        "encoder": FakeLoadedModel(
            encoder, config=SimpleNamespace(base=BaseModelType.StableDiffusionXL, format=ModelFormat.Diffusers)
        ),
        "tokenizer": FakeLoadedModel(tokenizer),
        "lora": SimpleNamespace(model=patch, model_in_ram=nullcontext),
    }.__getitem__

    cond, _ = SDXLPromptInvocationBase().run_clip_compel(context, clip, "a", projected, lora_prefix, False, [])

    reference.encoder.layers[0].mlp.fc1.weight[:, 0] += 0.5
    # SDXL takes the penultimate hidden state after skipping the last layer.
    expected = reference(ids, output_hidden_states=True).hidden_states[-3]
    torch.testing.assert_close(cond, expected)
    torch.testing.assert_close(encoder(ids).last_hidden_state, original)


def test_sdxl_run_clip_compel_uses_compute_device_for_partially_loaded_model(monkeypatch):
    # Regression test for #9373: the encoder's weights are all offloaded to CPU (effective device == CPU), but its
    # intended compute device is the accelerator. compel must build on the intended compute device, not the current
    # residency, or the whole encode silently runs on the CPU.
    module_path = "invokeai.app.invocations.text_encoder.compel"
    compute_device = torch.device("meta")
    text_encoder = FakeClipTextEncoder(effective_device=torch.device("cpu"))
    tokenizer = FakeTokenizer()
    text_encoder_info = FakeLoadedModel(
        text_encoder, config=SimpleNamespace(base="sdxl", format=ModelFormat.Diffusers), compute_device=compute_device
    )
    tokenizer_info = FakeLoadedModel(tokenizer)

    mock_context = MagicMock()
    mock_context.models.load.side_effect = [text_encoder_info, tokenizer_info]
    mock_context.config.get.return_value.log_tokenization = False
    mock_context.util.signal_progress = MagicMock()

    monkeypatch.setattr(f"{module_path}.CLIPTextModel", FakeClipTextEncoder)
    monkeypatch.setattr(f"{module_path}.CLIPTextModelWithProjection", FakeClipTextEncoder)
    monkeypatch.setattr(f"{module_path}.CLIPTokenizer", FakeTokenizer)
    monkeypatch.setattr(f"{module_path}.Compel", FakeCompel)
    monkeypatch.setattr(
        "invokeai.backend.text_encoder.LayerPatcher.apply_smart_model_patches", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(f"{module_path}.ModelPatcher.apply_clip_skip", lambda *args, **kwargs: nullcontext())

    base = SDXLPromptInvocationBase()
    cond, pooled = base.run_clip_compel(
        context=mock_context,
        clip_field=SimpleNamespace(
            text_encoder=SimpleNamespace(), tokenizer=SimpleNamespace(), loras=[], skipped_layers=0
        ),
        prompt="test prompt",
        get_pooled=False,
        lora_prefix="lora_te1_",
        zero_on_empty=False,
        applied_loras=[],
    )

    assert FakeCompel.last_init_device == compute_device
    assert cond.shape == (1, 4, 4)
    assert pooled is None


def test_sdxl_run_clip_compel_uses_cpu_for_cpu_only_model(monkeypatch):
    # A cpu_only text encoder has compute_device == CPU; compel must build on the CPU.
    module_path = "invokeai.app.invocations.text_encoder.compel"
    text_encoder = FakeClipTextEncoder(effective_device=torch.device("cpu"))
    tokenizer = FakeTokenizer()
    text_encoder_info = FakeLoadedModel(
        text_encoder,
        config=SimpleNamespace(base="sdxl", format=ModelFormat.Diffusers),
        compute_device=torch.device("cpu"),
    )
    tokenizer_info = FakeLoadedModel(tokenizer)

    mock_context = MagicMock()
    mock_context.models.load.side_effect = [text_encoder_info, tokenizer_info]
    mock_context.config.get.return_value.log_tokenization = False
    mock_context.util.signal_progress = MagicMock()

    monkeypatch.setattr(f"{module_path}.CLIPTextModel", FakeClipTextEncoder)
    monkeypatch.setattr(f"{module_path}.CLIPTextModelWithProjection", FakeClipTextEncoder)
    monkeypatch.setattr(f"{module_path}.CLIPTokenizer", FakeTokenizer)
    monkeypatch.setattr(f"{module_path}.Compel", FakeCompel)
    monkeypatch.setattr(
        "invokeai.backend.text_encoder.LayerPatcher.apply_smart_model_patches", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(f"{module_path}.ModelPatcher.apply_clip_skip", lambda *args, **kwargs: nullcontext())

    base = SDXLPromptInvocationBase()
    base.run_clip_compel(
        context=mock_context,
        clip_field=SimpleNamespace(
            text_encoder=SimpleNamespace(), tokenizer=SimpleNamespace(), loras=[], skipped_layers=0
        ),
        prompt="test prompt",
        get_pooled=False,
        lora_prefix="lora_te1_",
        zero_on_empty=False,
        applied_loras=[],
    )

    assert FakeCompel.last_init_device == torch.device("cpu")


@pytest.mark.parametrize(("style", "second_prompt"), [("", "a fox"), ("  ", "a fox"), ("oil painting", "oil painting")])
def test_sdxl_hands_the_second_encoder_the_style_or_else_the_prompt(
    monkeypatch: pytest.MonkeyPatch, style: str, second_prompt: str
) -> None:
    class _Reached(Exception):
        pass

    encoded: list[tuple[str, str]] = []

    def run_clip_compel(_self, _context, clip_field, prompt, *_args, **_kwargs):
        encoded.append((clip_field.name, prompt))
        if clip_field.name == "second":
            raise _Reached
        return torch.zeros(1, 77, 768), None

    monkeypatch.setattr(SDXLPromptInvocationBase, "run_clip_compel", run_clip_compel)
    node = SDXLCompelPromptInvocation.model_construct(
        prompt="a fox", style=style, clip=SimpleNamespace(name="first"), clip2=SimpleNamespace(name="second")
    )

    with pytest.raises(_Reached):
        node.invoke(MagicMock())

    assert encoded == [("first", "a fox"), ("second", second_prompt)]
