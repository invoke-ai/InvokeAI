from contextlib import contextmanager, nullcontext
from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from compel import Compel, ReturnedEmbeddingsType
from compel.embeddings_provider import EmbeddingsProvider
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from invokeai.app.invocations.text_encoder import compel as compel_module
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
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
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
        self.model = self._model = model
        self.config = config
        self._compute_device = compute_device

    @property
    def compute_device(self) -> torch.device:
        return self._compute_device

    @contextmanager
    def model_on_device(self):
        yield (None, self._model)

    def temporary_host_allocation(self, estimate):
        pytest.fail("No textual inversion was requested")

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

    parse_prompt_string = staticmethod(Compel.parse_prompt_string)

    def build_conditioning_tensor_for_conjunction(self, conjunction):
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
            SDXLPromptInvocationBase().run_clip_compel(context, clip, prompt, True, "lora_te2_", False)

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
        "encoder": FakeLoadedModel(encoder, config=SimpleNamespace(base=BaseModelType.StableDiffusionXL)),
        "tokenizer": FakeLoadedModel(tokenizer),
        "lora": SimpleNamespace(model=patch, model_in_ram=nullcontext),
    }.__getitem__

    cond, _ = SDXLPromptInvocationBase().run_clip_compel(context, clip, "a", projected, lora_prefix, False)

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


# "a" and "b" are words. The other characters are compel syntax or part of a trigger: any of them left in a prompt
# after a trigger is removed changes the result.
_TI_TOKENS = ["<|startoftext|>", "<|endoftext|>"] + [
    c + end for c in 'abxy<>()",.!+-0125\\\ue000' for end in ("", "</w>")
]
_TI_VOCAB = {token: i for i, token in enumerate(_TI_TOKENS)}


@lru_cache
def _tiny_text_encoder(width: int) -> CLIPTextModel | CLIPTextModelWithProjection:
    """A real tiny CLIP-L (width 768) or CLIP-G (width 1280). Built once: at these widths each weighs tens of MB."""
    config = CLIPTextConfig(
        vocab_size=len(_TI_VOCAB),
        hidden_size=width,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        projection_dim=8,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
    )
    encoder_type = CLIPTextModelWithProjection if width == 1280 else CLIPTextModel
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        return encoder_type(config).eval()


def _sdxl_context(embeddings, base=BaseModelType.StableDiffusionXL, max_length=16):
    """A context with a real tiny CLIP-L (width 768), CLIP-G (width 1280), their CLIP fields and embeddings by name."""
    tokenizer = CLIPTokenizer(vocab=_TI_VOCAB, merges=[], model_max_length=max_length)
    models = {"tokenizer": FakeLoadedModel(tokenizer)}
    clips = {}
    for width in (768, 1280):
        info = FakeLoadedModel(_tiny_text_encoder(width), config=SimpleNamespace(base=base))
        info.temporary_host_allocation = lambda estimate: nullcontext()
        models[f"encoder-{width}"] = info
        clips[width] = SimpleNamespace(
            text_encoder=f"encoder-{width}", tokenizer="tokenizer", loras=[], skipped_layers=0
        )

    for name, ti in embeddings.items():
        if not isinstance(ti, TextualInversionModelRaw):
            vectors, ti = ti, TextualInversionModelRaw()
            ti.embedding, ti.embedding_2 = vectors if isinstance(vectors, tuple) else (vectors, None)
        models[name] = SimpleNamespace(
            model=ti, config=SimpleNamespace(base=base), model_in_ram=lambda m=ti: nullcontext(m)
        )

    def load(key):
        if key not in models:
            raise UnknownModelException(key)
        return models[key]

    context = MagicMock()
    context.models.load.side_effect = load
    context.models.load_by_attrs.side_effect = UnknownModelException
    context.config.get.return_value.log_tokenization = False
    return context, clips


def _encode_with_embeddings(
    width, prompt, embeddings, base=BaseModelType.StableDiffusionXL, zero_on_empty=False, max_length=16
):
    """Run run_clip_compel on the encoder of the given width. Only CLIP-G is asked for the pooled output."""
    context, clips = _sdxl_context(embeddings, base, max_length)
    result = SDXLPromptInvocationBase().run_clip_compel(
        context, clips[width], prompt, width == 1280, "lora_te_", zero_on_empty
    )
    return result, context


def _saved_embeds(invocation_type, embeddings, max_length=16, base=BaseModelType.StableDiffusionXL, **fields):
    """Run a prompt node with CLIP-L as its first encoder and return the conditioning it saves."""
    context, clips = _sdxl_context(embeddings, base, max_length)
    context.conditioning.save.return_value = "conditioning"
    if "clip2" in invocation_type.model_fields:
        fields["clip2"] = clips[1280]
    invocation_type.model_construct(clip=clips[768], **fields).invoke(context)
    return context.conditioning.save.call_args.args[0].conditionings[0]


def _vectors(width, seed=1):
    return torch.randn((2, width), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("zero_on_empty", [False, True])
@pytest.mark.parametrize(("width", "other_width"), [(768, 1280), (1280, 768)])
@pytest.mark.parametrize(
    ("prompt", "without_trigger"),
    [
        # A reference is the prompt with only the trigger and what applied to it alone deleted: the space stays.
        ("a <x> b", "a  b"),
        ("<x> a <x>", " a "),
        ("a <x>++ b", "a  b"),
        ("a (<x>)0.5 b", "a  b"),
        ("(a <x>)1.5 b", "(a )1.5 b"),
        ("a++ (<x>)0.5 b", "a++  b"),
        ("(a)1.50 <x>- b", "(a)1.50  b"),
        ("a <x>.attend(1.5) b", "a  b"),
        ('"a <x>".attend(1.5) b', '"a ".attend(1.5) b'),
        ("((<x>)1.5)0.5 b", " b"),
        ("(<x> <x>)0.5 b", " b"),
        # To the tokenizer ",," is not ", ,".
        ("a, <x>, b", "a, , b"),
        ("a, (<x>)0.5, b", "a, , b"),
        # Where the neighbors touch, compel puts no space between the commas, but does between the parsed fragments.
        ("a,(<x>)0.5,b", "a,,b"),
        ("a,<x>++,b", "a,,b"),
        # "!!" and "! !" are different tokens too.
        ("(a!(<x>)!b)1.2", "(a!!b)1.2"),
        ("(a! (<x>)!b)1.2", "(a! !b)1.2"),
        # compel reads "2." as a weight, as it does "2.0" and "2".
        ("a (<x>)2. b", "a  b"),
        ("a (<x>)2.0 b", "a  b"),
        ("a (<x>)2 b", "a  b"),
        ('("a (<x>)2. b", "b").and()', '("a  b", "b").and()'),
        ("a <x>, b", "a , b"),
        ("a. <x> b", "a.  b"),
        ("(a, <x>, b)1.5", "(a, , b)1.5"),
        ("(<x>)", ""),
        ("(<x>)0.5", ""),
        ("<x>", ""),
        ('("(<x>)0.5", "b").and()', '("", "b").and()'),
        ("(<x>, b).and()", '("", b).and()'),
        ('("(<x>)0.5", "b").add()', '("", "b").add()'),
        (r"a \(<x>\) b", r"a \(\) b"),
        # compel reads the dot of this name as syntax inside parentheses.
        ("a (<x.1>)0.5 b", "a  b"),
        ('"<x>"1.5 b', " b"),
        # compel allows space before ".attend" and before its bracket.
        ("a <x> .attend(1.5) b", "a  b"),
        ("a (<x>) .attend(1.5) b", "a  b"),
        ('a "<x>" .attend(1.5) b', "a  b"),
        ("a <x>.attend (1.5) b", "a  b"),
        ("<x> .attend(0.5)", ""),
        # Nothing but space is left.
        (" <x> ", ""),
        # An escaped quote does not open a quoted part.
        (r'\" "<x>" b', r"\"  b"),
        (r'a \" "<x>"1.5 b', r"a \"  b"),
        ("a \ue000 b <x>", "a \ue000 b "),
    ],
)
@torch.no_grad()
def test_sdxl_leaves_out_an_embedding_made_only_for_the_other_encoder(
    width, other_width, prompt, without_trigger, zero_on_empty
):
    embeddings = {name: _vectors(other_width) for name in ("x", "x.1")}
    (cond, pooled), context = _encode_with_embeddings(width, prompt, embeddings, zero_on_empty=zero_on_empty)
    (expected, expected_pooled), _ = _encode_with_embeddings(width, without_trigger, {}, zero_on_empty=zero_on_empty)

    torch.testing.assert_close(cond, expected)
    torch.testing.assert_close(pooled, expected_pooled)
    context.logger.warning.assert_called_once()
    message = context.logger.warning.call_args.args[0]
    assert '"x' in message and str(width) in message and str(other_width) in message


@pytest.mark.parametrize("width", [768, 1280])
@pytest.mark.parametrize(("prompt", "without_trigger"), [("<x>", ""), ("(<x>)0.5", ""), ("a (<x>)0.5 b", "a  b")])
@torch.no_grad()
def test_sdxl_conditioning_does_not_depend_on_finding_the_text(monkeypatch, width, prompt, without_trigger):
    # The text without the trigger is a best effort; this is what remains when it finds no candidate.
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel._removal_candidates", lambda *args: iter(()))
    (cond, _), _ = _encode_with_embeddings(width, prompt, {"x": _vectors(2048 - width)}, zero_on_empty=True)
    (expected, _), _ = _encode_with_embeddings(width, without_trigger, {}, zero_on_empty=True)

    torch.testing.assert_close(cond, expected)


@pytest.mark.parametrize(
    ("prompt", "without_trigger"),
    [
        ("a <x>.swap(b) b", 'a "".swap(b) b'),
        ("a b.swap(<x> a) b", "a b.swap(a) b"),
        ("a <x>.swap(<x>) b", "a b"),
        ('"a <x>".swap(b)', '"a".swap(b)'),
        # The sign belongs to the word the first trigger is glued to.
        ("b<x>- <x>.attend(-)", "b-"),
    ],
)
def test_removing_a_trigger_keeps_the_parsed_prompt(prompt, without_trigger):
    # Structure only: compel 2.4.0 cannot encode .swap().
    conjunction, _ = compel_module._remove_triggers(prompt, ["x"])

    assert conjunction == Compel.parse_prompt_string(without_trigger)


@pytest.mark.parametrize(
    ("prompt", "words"),
    [
        # Deleting the brackets too would leave "(ab)1.2", one word of the two.
        ("(a(<x>)b)1.2", "(a b)1.2"),
        # A combining mark belongs to its word.
        ("(a\u0301(<x>)b)1.2", "(a\u0301 b)1.2"),
        ("(a(<x>)\u0301b)1.2", "(a \u0301b)1.2"),
    ],
)
def test_removing_a_trigger_does_not_join_the_words_around_it(prompt, words):
    _, text = compel_module._remove_triggers(prompt, ["x"])

    assert Compel.parse_prompt_string(text) == Compel.parse_prompt_string(words)


def test_removing_a_trigger_takes_its_brackets_from_between_punctuation():
    # compel reads "a!" and "!b" apart, and joins them with a space that the text does not have.
    _, text = compel_module._remove_triggers("(a!(<x>)!b)1.2", ["x"])

    assert text == "(a!!b)1.2"


@torch.no_grad()
def test_sdxl_prompt_node_keeps_the_clauses_of_both_encoders_aligned():
    prompt = '("(<x>)0.5", "b").and()'
    embeddings = {"x": _vectors(1280)}
    embeds = _saved_embeds(SDXLCompelPromptInvocation, embeddings, prompt=prompt, style="").embeds
    (clip_l, _), _ = _encode_with_embeddings(768, '("", "b").and()', {})
    (clip_g, _), _ = _encode_with_embeddings(1280, prompt, embeddings)

    torch.testing.assert_close(embeds[..., :768], clip_l)
    torch.testing.assert_close(embeds[..., 768:], clip_g)
    assert (embeds[..., :768].abs().sum(dim=-1) > 0).all()


@pytest.mark.parametrize("width", [768, 1280])
# compel cannot encode a .blend() with any text left in it.
@pytest.mark.parametrize(
    "prompt", ['("<x>", "<x>").and()', '("(<x>)0.5", "", "<x>++").and()', '("<x>", "(<x>)0.5").blend(1, 1)']
)
@torch.no_grad()
def test_sdxl_counts_a_prompt_as_empty_when_no_clause_keeps_anything(width, prompt):
    (cond, pooled), _ = _encode_with_embeddings(width, prompt, {"x": _vectors(2048 - width)}, zero_on_empty=True)

    torch.testing.assert_close(cond, torch.zeros((1, 77, width)))
    if width == 1280:
        assert not pooled.any()


@torch.no_grad()
def test_sdxl_prompt_node_zeroes_the_encoder_that_keeps_no_clause():
    prompt = '("<x>", "<x>").and()'
    embeddings = {"x": _vectors(768)}
    conditioning = _saved_embeds(SDXLCompelPromptInvocation, embeddings, max_length=77, prompt=prompt, style="")
    (clip_l, _), _ = _encode_with_embeddings(768, prompt, embeddings, max_length=77)

    torch.testing.assert_close(conditioning.embeds[..., :768], clip_l)
    assert not conditioning.embeds[..., 768:].any()
    assert not conditioning.pooled_embeds.any()


@pytest.mark.parametrize("width", [768, 1280])
@pytest.mark.parametrize("first_clause_words", [74, 75, 76])
# The UI sends the prompt as the style too.
@pytest.mark.parametrize("style_of", [lambda p: "", lambda p: p, lambda p: f" {p}\n"], ids=["blank", "same", "spaced"])
@torch.no_grad()
def test_sdxl_prompt_node_aligns_each_clause_of_both_encoders(width, first_clause_words, style_of):
    # With 75 words the trigger starts a second 77-token block, only on the encoder that applies it.
    prompt = f'("{"a " * first_clause_words}<x>", "b").and()'
    embeddings = {"x": _vectors(width)[:1]}
    embeds = _saved_embeds(
        SDXLCompelPromptInvocation, embeddings, max_length=77, prompt=prompt, style=style_of(prompt)
    ).embeds
    (b_l, _), _ = _encode_with_embeddings(768, "b", {}, max_length=77)
    (b_g, _), _ = _encode_with_embeddings(1280, "b", {}, max_length=77)

    start = 77 if first_clause_words == 74 else 154
    assert embeds.shape[1] == start + 77
    torch.testing.assert_close(embeds[:, start:, :768], b_l)
    torch.testing.assert_close(embeds[:, start:, 768:], b_g)


@pytest.mark.parametrize("longer_width", [768, 1280])
@torch.no_grad()
def test_sdxl_prompt_node_aligns_the_clauses_of_an_embedding_with_more_vectors_for_one_encoder(longer_width):
    # A dual embedding, the CLIP-G set first. Its two vectors need a second 77-token block where its one vector does not.
    clip_g, clip_l = (_vectors(width)[: 2 if width == longer_width else 1] for width in (1280, 768))
    prompt = f'("{"a " * 74}<x>", "b").and()'
    embeddings = {"x": (clip_g, clip_l)}
    embeds = _saved_embeds(SDXLCompelPromptInvocation, embeddings, max_length=77, prompt=prompt, style="").embeds
    (b_l, _), _ = _encode_with_embeddings(768, "b", {}, max_length=77)
    (b_g, _), _ = _encode_with_embeddings(1280, "b", {}, max_length=77)

    assert embeds.shape[1] == 154 + 77
    torch.testing.assert_close(embeds[:, 154:, :768], b_l)
    torch.testing.assert_close(embeds[:, 154:, 768:], b_g)


@pytest.mark.parametrize(
    # Of the 75 tokens CLIP-G reads for the pooled output, 74 words leave one for the first vector, 75 none.
    ("words", "pooled_vectors"),
    [(73, (True, True)), (74, (True, False)), (75, (False, False))],
)
@torch.no_grad()
def test_sdxl_prompt_node_keeps_every_vector_of_a_trigger_behind_many_words(words, pooled_vectors):
    prompt = "a " * words + "<x>"

    def encode(vectors):
        # As the UI does, the prompt is also the style.
        return _saved_embeds(SDXLCompelPromptInvocation, {"x": vectors}, max_length=77, prompt=prompt, style=prompt)

    original = encode(_vectors(1280))
    for index, in_pooled in enumerate(pooled_vectors):
        vectors = _vectors(1280)
        vectors[index] = _vectors(1280, seed=2)[index]
        changed = encode(vectors)

        assert not torch.allclose(changed.embeds[..., 768:], original.embeds[..., 768:])
        assert torch.allclose(changed.pooled_embeds, original.pooled_embeds) != in_pooled


@pytest.mark.parametrize("width", [768, 1280])
@torch.no_grad()
def test_compel_keeps_the_words_after_a_multi_vector_embedding_of_a_long_prompt(width):
    embeddings = {"x": _vectors(width)}
    (cond, _), _ = _encode_with_embeddings(width, "<x> " + "a " * 20 + "b", embeddings)
    (without_b, _), _ = _encode_with_embeddings(width, "<x> " + "a " * 20, embeddings)

    assert cond.shape != without_b.shape or not torch.allclose(cond, without_b)


@torch.no_grad()
def test_sd1_prompt_node_keeps_the_words_after_a_multi_vector_embedding_of_a_long_prompt():
    def encode(prompt):
        embeddings = {"x": _vectors(768)}
        base = BaseModelType.StableDiffusion1
        return _saved_embeds(CompelInvocation, embeddings, base=base, prompt=prompt).embeds

    cond, without_b = encode("<x> " + "a " * 20 + "b"), encode("<x> " + "a " * 20)

    assert cond.shape != without_b.shape or not torch.allclose(cond, without_b)


@torch.no_grad()
def test_sdxl_prompt_node_does_not_align_the_clauses_of_a_style_prompt_with_the_prompt():
    # The clauses of two different texts do not correspond: only the shorter encoder output is padded, at its end.
    prompt, style = f'("{"a " * 30}", "b").and()', '("<x>b", "a").and()'
    embeddings = {"x": _vectors(768)}
    embeds = _saved_embeds(SDXLCompelPromptInvocation, embeddings, prompt=prompt, style=style).embeds
    (clip_l, _), _ = _encode_with_embeddings(768, prompt, embeddings)
    (clip_g, _), _ = _encode_with_embeddings(1280, style, embeddings)

    assert clip_g.shape[1] < clip_l.shape[1]
    torch.testing.assert_close(embeds[..., :768], clip_l)
    torch.testing.assert_close(embeds[:, : clip_g.shape[1], 768:], clip_g)
    assert not embeds[:, clip_g.shape[1] :, 768:].any()


@pytest.mark.parametrize(
    ("prompt", "without_trigger"),
    [
        ("a (<x>)0.5 b", "a  b"),
        ("(<x>, b).and()", '("", b).and()'),
        # compel cannot weight the parts of .and() when it is also asked for the pooled output, as CLIP-G is.
        ('("a <x>", "b").and(1, 0.5)', '("a ", "b").and(1, 0.5)'),
    ],
)
@torch.no_grad()
def test_sd1_prompt_node_wired_to_sdxl_clip_leaves_out_the_other_encoders_embedding(prompt, without_trigger):
    embeds = _saved_embeds(CompelInvocation, {"x": _vectors(1280)}, prompt=prompt).embeds
    expected = _saved_embeds(CompelInvocation, {}, prompt=without_trigger).embeds

    torch.testing.assert_close(embeds, expected)


@torch.no_grad()
def test_sdxl_reads_a_dual_embedding_with_a_one_dimensional_clip_g(tmp_path):
    clip_l, clip_g = _vectors(768)[:1], _vectors(1280)[:1]
    results = []
    for name, stored_clip_g in (("flat", clip_g[0].clone()), ("matrix", clip_g)):
        save_file({"clip_g": stored_clip_g, "clip_l": clip_l}, tmp_path / f"{name}.safetensors")
        ti = TextualInversionModelRaw.from_checkpoint(tmp_path / f"{name}.safetensors")
        (cond, _), _ = _encode_with_embeddings(768, "a <x> b", {"x": ti})
        results.append(cond)

    (without, _), _ = _encode_with_embeddings(768, "a b", {})
    torch.testing.assert_close(results[0], results[1])
    assert results[0].shape != without.shape or not torch.allclose(results[0], without)


@torch.no_grad()
def test_sdxl_encodes_the_prompt_as_written_when_no_embedding_is_left_out(monkeypatch):
    prompt = "a <x>  (b)1.50"
    parsed, pooled_texts = [], []
    parse = Compel.parse_prompt_string
    get_pooled = EmbeddingsProvider.get_pooled_embeddings

    def record_parse(text):
        parsed.append(text)
        return parse(text)

    def record_pooled(provider, texts, *args, **kwargs):
        pooled_texts.extend(texts)
        return get_pooled(provider, texts, *args, **kwargs)

    monkeypatch.setattr(Compel, "parse_prompt_string", record_parse)
    monkeypatch.setattr(EmbeddingsProvider, "get_pooled_embeddings", record_pooled)
    _encode_with_embeddings(1280, prompt, {"x": _vectors(1280)})

    assert parsed == [prompt]
    assert pooled_texts == [prompt]


@pytest.mark.parametrize(
    ("prompt", "without_trigger"),
    [("a <x> <y> b", "a  <y> b"), ('("a <y>", "<x>").and()', '("a <y>", "").and()')],
)
@torch.no_grad()
def test_sdxl_still_applies_the_other_embeddings_of_a_prompt(prompt, without_trigger):
    fitting = _vectors(768)
    (cond, _), _ = _encode_with_embeddings(768, prompt, {"x": _vectors(1280), "y": fitting})
    (expected, _), _ = _encode_with_embeddings(768, without_trigger, {"y": fitting})
    (changed, _), _ = _encode_with_embeddings(768, without_trigger, {"y": _vectors(768, seed=2)})

    torch.testing.assert_close(cond, expected)
    assert not torch.allclose(cond, changed)


@pytest.mark.parametrize(
    ("width", "embedding"),
    [
        (768, _vectors(768)),
        (1280, _vectors(1280)),
        # A dual embedding: the 768 vectors are the second set.
        (768, (_vectors(1280), _vectors(768))),
    ],
)
@torch.no_grad()
def test_sdxl_applies_an_embedding_with_vectors_for_the_encoder(width, embedding):
    (cond, pooled), context = _encode_with_embeddings(width, "a <x> b", {"x": embedding})
    (changed, changed_pooled), _ = _encode_with_embeddings(width, "a <x> b", {"x": _vectors(width, seed=2)})
    (without, _), _ = _encode_with_embeddings(width, "a b", {})

    # BOS, "a", the two vectors, "b" and EOS: the positions before the vectors do not see them.
    torch.testing.assert_close(cond[:, :2], without[:, :2])
    assert not torch.allclose(cond[:, 2:4], changed[:, 2:4])
    if pooled is not None:
        assert not torch.allclose(pooled, changed_pooled)
    context.logger.warning.assert_not_called()


@pytest.mark.parametrize("width", [768, 1280])
@pytest.mark.parametrize(
    "prompt",
    # compel splits "<x.1>" apart inside brackets and quotes, so a weight or .and() keeps such a name from being used.
    ["a <x.1> b", "a <x.1>.attend(1.5) b", "<y> <x.1> b"],
)
@torch.no_grad()
def test_sdxl_reads_the_vectors_of_a_fitting_embedding_with_a_dot_in_its_name(width, prompt):
    other = _vectors(2048 - width)
    (cond, _), _ = _encode_with_embeddings(width, prompt, {"x.1": _vectors(width), "y": other})
    (changed, _), _ = _encode_with_embeddings(width, prompt, {"x.1": _vectors(width, seed=2), "y": other})

    assert not torch.allclose(cond, changed)


@torch.no_grad()
def test_sdxl_weights_the_clauses_of_a_conjunction_as_compel_does():
    # compel cannot do this where it is also asked for the pooled output, as CLIP-G is.
    prompt = '("a b", "b").and(0.5, 1.7)'
    (cond, _), _ = _encode_with_embeddings(768, prompt, {})
    compel = Compel(
        tokenizer=CLIPTokenizer(vocab=_TI_VOCAB, merges=[], model_max_length=16),
        text_encoder=_tiny_text_encoder(768),
        returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
        truncate_long_prompts=False,
    )

    torch.testing.assert_close(cond, compel.build_conditioning_tensor(prompt))


@pytest.mark.parametrize(
    ("base", "embedding_width"),
    [(BaseModelType.StableDiffusionXL, 1024), (BaseModelType.StableDiffusion1, 1280)],
)
def test_compel_rejects_an_embedding_of_a_foreign_width(base, embedding_width):
    with pytest.raises(ValueError, match="token dimension"):
        _encode_with_embeddings(768, "a <x> b", {"x": _vectors(embedding_width)}, base=base)
