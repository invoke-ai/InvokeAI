from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from invokeai.app.invocations.text_encoder.compel import CompelInvocation, SDXLPromptInvocationBase
from invokeai.app.services.model_records import UnknownModelException
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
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

    @contextmanager
    def model_on_device(self):
        yield (None, self._model)

    def __enter__(self):
        return self._model

    def __exit__(self, exc_type, exc, tb):
        return False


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


@contextmanager
def fake_apply_ti(tokenizer, text_encoder, ti_list):
    del text_encoder, ti_list
    yield tokenizer, object()


@pytest.mark.parametrize("base", [BaseModelType.StableDiffusion1, BaseModelType.StableDiffusionXL])
def test_compel_pins_textual_inversions_by_key_and_name_until_conditioning_finishes(monkeypatch, base):
    tokenizer = CLIPTokenizer(vocab={"<|startoftext|>": 0, "<|endoftext|>": 1}, merges=[])
    encoder = CLIPTextModel(
        CLIPTextConfig(
            vocab_size=len(tokenizer),
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=1,
        )
    )
    config = SimpleNamespace(base=base)
    clip = SimpleNamespace(text_encoder="encoder", tokenizer="tokenizer", loras=[], skipped_layers=0)
    cache = ModelCache(
        execution_device="cpu",
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        max_ram_cache_size_gb=1,
        shared_cpu_weights=None,
    )

    def loaded_ti(key):
        record, claim = cache.get_with_first_use_claim(key)
        return LoadedModel(config, record, cache, first_use_claim=claim)

    def load(key):
        if key == "encoder":
            return FakeLoadedModel(encoder, config)
        if key == "tokenizer":
            return FakeLoadedModel(tokenizer)
        if key == "by-key":
            return loaded_ti(key)
        raise UnknownModelException(key)

    def load_by_attrs(**attrs):
        if attrs == {"name": "by-name", "base": base, "type": ModelType.TextualInversion}:
            return loaded_ti("by-name")
        raise UnknownModelException(attrs)

    class CheckingCompel(FakeCompel):
        def __init__(self, tokenizer, **kwargs):
            super().__init__(**kwargs)
            self.ids = tokenizer.convert_tokens_to_ids(["<by-key>", "<by-name>"])

        def build_conditioning_tensor_for_conjunction(self, conjunction):
            weights = encoder.get_input_embeddings().weight
            torch.testing.assert_close(weights[self.ids], torch.arange(16, dtype=torch.float32).reshape(2, 8))
            assert cache.locks_held() == 2
            if base == BaseModelType.StableDiffusionXL:
                raise RuntimeError("conditioning failed")
            return super().build_conditioning_tensor_for_conjunction(conjunction)

    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.Compel", CheckingCompel)
    context = MagicMock()
    context.models.load.side_effect = load
    context.models.load_by_attrs.side_effect = load_by_attrs
    context.config.get.return_value.log_tokenization = False
    context.conditioning.save.return_value = "conditioning"
    prompt = "<by-key> <missing> <by-name>"
    try:
        for i, key in enumerate(("by-key", "by-name")):
            ti = TextualInversionModelRaw()
            ti.embedding = torch.arange(i * 8, i * 8 + 8, dtype=torch.float32).reshape(1, 8)
            cache.put(key, ti, prefetch=True)

        if base == BaseModelType.StableDiffusion1:
            CompelInvocation.model_construct(prompt=prompt, clip=clip).invoke(context)
        else:
            with pytest.raises(RuntimeError, match="conditioning failed"):
                SDXLPromptInvocationBase().run_clip_compel(context, clip, prompt, True, "lora_te2_", False)
        assert cache.locks_held() == 0
    finally:
        cache.shutdown()


def test_sdxl_run_clip_compel_uses_compute_device_for_partially_loaded_model(monkeypatch):
    # Regression test for #9373: the encoder's weights are all offloaded to CPU (effective device == CPU), but its
    # intended compute device is the accelerator. compel must build on the intended compute device, not the current
    # residency, or the whole encode silently runs on the CPU.
    module_path = "invokeai.app.invocations.text_encoder.compel"
    compute_device = torch.device("meta")
    text_encoder = FakeClipTextEncoder(effective_device=torch.device("cpu"))
    tokenizer = FakeTokenizer()
    text_encoder_info = FakeLoadedModel(
        text_encoder, config=SimpleNamespace(base="sdxl"), compute_device=compute_device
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
    monkeypatch.setattr(f"{module_path}.LayerPatcher.apply_smart_model_patches", lambda **kwargs: nullcontext())
    monkeypatch.setattr(f"{module_path}.ModelPatcher.apply_clip_skip", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(f"{module_path}.ModelPatcher.apply_ti", fake_apply_ti)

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
        text_encoder, config=SimpleNamespace(base="sdxl"), compute_device=torch.device("cpu")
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
    monkeypatch.setattr(f"{module_path}.LayerPatcher.apply_smart_model_patches", lambda **kwargs: nullcontext())
    monkeypatch.setattr(f"{module_path}.ModelPatcher.apply_clip_skip", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(f"{module_path}.ModelPatcher.apply_ti", fake_apply_ti)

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
    )

    assert FakeCompel.last_init_device == torch.device("cpu")
