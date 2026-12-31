"""Tests that text-encoder invocations record only LoRAs actually applied by LayerPatcher, tagged as text_encoder."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.invocations.model import (
    CLIPField,
    LoRAField,
    MistralEncoderField,
    ModelIdentifierField,
    Qwen3EncoderField,
    Qwen3VLEncoderField,
    T5EncoderField,
)
from invokeai.app.invocations.text_encoder.anima_text_encoder import AnimaTextEncoderInvocation
from invokeai.app.invocations.text_encoder.compel import (
    CompelInvocation,
    SDXLCompelPromptInvocation,
    SDXLRefinerCompelPromptInvocation,
)
from invokeai.app.invocations.text_encoder.flux2_dev_text_encoder import Flux2DevTextEncoderInvocation
from invokeai.app.invocations.text_encoder.flux2_klein_text_encoder import Flux2KleinTextEncoderInvocation
from invokeai.app.invocations.text_encoder.flux_text_encoder import FluxTextEncoderInvocation
from invokeai.app.invocations.text_encoder.krea2_text_encoder import Krea2TextEncoderInvocation
from invokeai.app.invocations.text_encoder.lora_tracking import (
    record_candidate_lora,
    track_applied_loras,
    track_patch_candidates,
)
from invokeai.app.invocations.text_encoder.sd3_text_encoder import Sd3TextEncoderInvocation
from invokeai.app.invocations.text_encoder.z_image_text_encoder import ZImageTextEncoderInvocation
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.lora_conversions.anima_lora_constants import (
    ANIMA_LORA_QWEN3_PREFIX,
    ANIMA_LORA_TRANSFORMER_PREFIX,
)
from invokeai.backend.patches.lora_conversions.flux_lora_constants import (
    FLUX_LORA_CLIP_PREFIX,
    FLUX_LORA_T5_PREFIX,
    FLUX_LORA_TRANSFORMER_PREFIX,
)
from invokeai.backend.patches.lora_conversions.krea2_lora_constants import (
    KREA2_LORA_QWEN3VL_PREFIX,
    KREA2_LORA_TRANSFORMER_PREFIX,
)
from invokeai.backend.patches.lora_conversions.sd3_lora_constants import (
    SD3_LORA_CLIP_G_PREFIX,
    SD3_LORA_CLIP_L_PREFIX,
    SD3_LORA_TRANSFORMER_PREFIX,
)
from invokeai.backend.patches.lora_conversions.z_image_lora_constants import (
    Z_IMAGE_LORA_QWEN3_PREFIX,
    Z_IMAGE_LORA_TRANSFORMER_PREFIX,
)
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.util.devices import TorchDevice

HIDDEN = 8
RANK = 2


class _TinyEncoder(torch.nn.Module):
    """Minimal module with one addressable Linear at `proj` and float32 dtype."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.dtype = torch.float32
        self.config = SimpleNamespace(max_position_embeddings=4, hidden_size=HIDDEN)

    def eval(self):
        return self


def _model_id(key: str, base: BaseModelType, model_type: ModelType) -> ModelIdentifierField:
    return ModelIdentifierField(key=key, hash="h", name=key, base=base, type=model_type)


def _lora_field(key: str, base: BaseModelType, weight: float) -> LoRAField:
    return LoRAField(lora=_model_id(key, base, ModelType.LoRA), weight=weight)


def _make_patch(key: str) -> ModelPatchRaw:
    layer = LoRALayer(
        up=torch.ones(HIDDEN, RANK, dtype=torch.float32),
        mid=None,
        down=torch.ones(RANK, HIDDEN, dtype=torch.float32),
        alpha=None,
        bias=None,
    )
    return ModelPatchRaw({key: layer})


class _LoadedModel:
    """Minimal stand-in for LoadedModel supporting both direct `with info` and `info.model_on_device()`."""

    def __init__(
        self,
        model: object,
        *,
        model_format: ModelFormat = ModelFormat.Diffusers,
        base: BaseModelType = BaseModelType.Flux,
        name: str = "enc",
    ) -> None:
        self.model = model
        self.compute_device = torch.device("cpu")
        self.config = SimpleNamespace(format=model_format, base=base, name=name)
        self.temporary_host_allocation = None

    @contextmanager
    def model_on_device(self, *args, **kwargs):
        yield {}, self.model

    def repair_required_tensors_on_device(self) -> int:
        return 0

    def __enter__(self):
        return self.model

    def __exit__(self, *args) -> bool:
        return False


def _loaded_model(
    model: object,
    *,
    model_format: ModelFormat = ModelFormat.Diffusers,
    base: BaseModelType = BaseModelType.Flux,
    name: str = "enc",
) -> _LoadedModel:
    return _LoadedModel(model, model_format=model_format, base=base, name=name)


def _make_context(
    loaded_by_key: dict[str, object],
    patches_by_key: dict[str, ModelPatchRaw],
    *,
    model_format: ModelFormat = ModelFormat.Diffusers,
) -> MagicMock:
    ctx = MagicMock()
    ctx.conditioning.save.return_value = "cond-0"
    ctx.config.get.return_value = SimpleNamespace(log_tokenization=False)
    ctx.models.get_config.return_value = SimpleNamespace(format=model_format)

    def _load(identifier: ModelIdentifierField, **_kwargs: object):
        if identifier.type == ModelType.LoRA:
            return SimpleNamespace(model=patches_by_key[identifier.key], model_in_ram=nullcontext)
        return loaded_by_key[identifier.key]

    ctx.models.load.side_effect = _load
    return ctx


def _lora_entries(output) -> list[tuple[str, float, str | None]]:
    loras = output.conditioning.loras
    if loras is None:
        return []
    return [(entry.model.key, entry.weight, entry.target) for entry in loras]


@pytest.fixture(autouse=True)
def _float32_dtypes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", lambda device: torch.float32)
    monkeypatch.setattr(TorchDevice, "choose_krea2_text_encoder_dtype", lambda device: torch.float32)
    monkeypatch.setattr(TorchDevice, "choose_anima_inference_dtype", lambda device: torch.float32)


def test_lora_tracking_resets_on_exception_and_noop_outside_scope() -> None:
    with track_patch_candidates() as outside_cb:
        assert outside_cb is None
        record_candidate_lora("ignored")

    with pytest.raises(RuntimeError, match="boom"):
        with track_applied_loras() as applied:
            with track_patch_candidates() as cb:
                assert cb is not None
                record_candidate_lora("first")
                cb(0)
                raise RuntimeError("boom")
    assert applied == ["first"]

    with track_patch_candidates() as after_error_cb:
        assert after_error_cb is None


@pytest.mark.parametrize("clip_format", [ModelFormat.Diffusers, ModelFormat.SDNQQuantized], ids=["dense", "sdnq"])
def test_flux_text_encoder_records_only_applied_loras(
    monkeypatch: pytest.MonkeyPatch, clip_format: ModelFormat
) -> None:
    t5_enc = _TinyEncoder()
    clip_enc = _TinyEncoder()
    apply_custom_layers_to_model(t5_enc)
    apply_custom_layers_to_model(clip_enc)

    monkeypatch.setattr("invokeai.app.invocations.text_encoder.flux_text_encoder.T5EncoderModel", _TinyEncoder)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.flux_text_encoder.CLIPTextModel", _TinyEncoder)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.flux_text_encoder.T5Tokenizer", object)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.flux_text_encoder.CLIPTokenizer", object)
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.flux_text_encoder.HFEncoder",
        lambda *a, **k: (lambda _prompt: torch.zeros(1, 4, HIDDEN)),
    )

    base = BaseModelType.Flux
    t5_id = _model_id("t5", base, ModelType.T5Encoder)
    clip_id = _model_id("clip", base, ModelType.CLIPEmbed)
    tok_id = _model_id("tok", base, ModelType.Main)

    patches = {
        "transformer-only": _make_patch(f"{FLUX_LORA_TRANSFORMER_PREFIX}proj"),
        "t5-zero": _make_patch(f"{FLUX_LORA_T5_PREFIX}proj"),
        "t5-applied": _make_patch(f"{FLUX_LORA_T5_PREFIX}proj"),
        "clip-unmatched": _make_patch(f"{FLUX_LORA_CLIP_PREFIX}missing_proj"),
        "clip-zero": _make_patch(f"{FLUX_LORA_CLIP_PREFIX}proj"),
        "clip-applied": _make_patch(f"{FLUX_LORA_CLIP_PREFIX}proj"),
    }
    ctx = _make_context(
        {
            "t5": _loaded_model(t5_enc, model_format=ModelFormat.T5Encoder, base=base),
            "clip": _loaded_model(clip_enc, model_format=clip_format, base=base),
            "tok": _loaded_model(object(), base=base),
        },
        patches,
    )

    # Exact case JPPhoto reproduced: transformer-only LoRA attached to encoders records nothing.
    no_match = FluxTextEncoderInvocation(
        prompt="a fox",
        t5_max_seq_len=256,
        t5_encoder=T5EncoderField(
            tokenizer=tok_id, text_encoder=t5_id, loras=[_lora_field("transformer-only", base, 0.8)]
        ),
        clip=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip_id,
            skipped_layers=0,
            loras=[_lora_field("transformer-only", base, 0.8)],
        ),
    ).invoke(ctx)
    assert no_match.conditioning.loras is None

    # Mixed unmatched, zero-weight, and matching LoRAs record only the applied ones with split encoder targets.
    mixed = FluxTextEncoderInvocation(
        prompt="a fox",
        t5_max_seq_len=256,
        t5_encoder=T5EncoderField(
            tokenizer=tok_id,
            text_encoder=t5_id,
            loras=[
                _lora_field("transformer-only", base, 0.8),
                _lora_field("t5-zero", base, 0.0),
                _lora_field("t5-applied", base, 0.6),
            ],
        ),
        clip=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip_id,
            skipped_layers=0,
            loras=[
                _lora_field("clip-unmatched", base, 0.7),
                _lora_field("clip-zero", base, 0.0),
                _lora_field("clip-applied", base, 0.4),
            ],
        ),
    ).invoke(ctx)
    assert _lora_entries(mixed) == [
        ("t5-applied", 0.6, "text_encoder_2"),
        ("clip-applied", 0.4, "text_encoder_1"),
    ]


def test_krea2_text_encoder_records_only_applied_loras(monkeypatch: pytest.MonkeyPatch) -> None:
    enc = _TinyEncoder()
    apply_custom_layers_to_model(enc)
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.krea2_text_encoder.encode_krea2_prompt",
        lambda *a, **k: (torch.zeros(1, 4, HIDDEN), torch.ones(1, 4, dtype=torch.bool), None),
    )

    base = BaseModelType.Krea2
    enc_id = _model_id("krea2-enc", base, ModelType.QwenVLEncoder)
    tok_id = _model_id("tok", base, ModelType.Main)
    patches = {
        "visual-unmatched": _make_patch(f"{KREA2_LORA_QWEN3VL_PREFIX}visual.proj"),
        "transformer-only": _make_patch(f"{KREA2_LORA_TRANSFORMER_PREFIX}proj"),
        "zero": _make_patch(f"{KREA2_LORA_QWEN3VL_PREFIX}proj"),
        "applied": _make_patch(f"{KREA2_LORA_QWEN3VL_PREFIX}proj"),
    }
    ctx = _make_context(
        {"krea2-enc": _loaded_model(enc, base=base), "tok": _loaded_model(object(), base=base)}, patches
    )

    out = Krea2TextEncoderInvocation(
        prompt="a lamp",
        qwen3_vl_encoder=Qwen3VLEncoderField(
            tokenizer=tok_id,
            text_encoder=enc_id,
            loras=[
                _lora_field("visual-unmatched", base, 0.9),
                _lora_field("transformer-only", base, 0.8),
                _lora_field("zero", base, 0.0),
                _lora_field("applied", base, 0.5),
            ],
        ),
    ).invoke(ctx)
    assert _lora_entries(out) == [("applied", 0.5, "text_encoder")]


def test_z_image_text_encoder_records_only_applied_loras(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeQwen3(_TinyEncoder):
        def forward(self, *args, **kwargs):
            return SimpleNamespace(hidden_states=[torch.zeros(1, 4, HIDDEN), torch.zeros(1, 4, HIDDEN)])

    class _FakeTok:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(
                input_ids=torch.zeros(1, 4, dtype=torch.long),
                attention_mask=torch.ones(1, 4, dtype=torch.long),
            )

    enc = _FakeQwen3()
    apply_custom_layers_to_model(enc)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.z_image_text_encoder.PreTrainedModel", _FakeQwen3)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.z_image_text_encoder.PreTrainedTokenizerBase", _FakeTok)

    base = BaseModelType.ZImage
    enc_id = _model_id("z-enc", base, ModelType.Qwen3Encoder)
    tok_id = _model_id("tok", base, ModelType.Main)
    patches = {
        "transformer-only": _make_patch(f"{Z_IMAGE_LORA_TRANSFORMER_PREFIX}proj"),
        "zero": _make_patch(f"{Z_IMAGE_LORA_QWEN3_PREFIX}proj"),
        "applied": _make_patch(f"{Z_IMAGE_LORA_QWEN3_PREFIX}proj"),
    }
    ctx = _make_context({"z-enc": _loaded_model(enc, base=base), "tok": _loaded_model(_FakeTok(), base=base)}, patches)

    out = ZImageTextEncoderInvocation(
        prompt="a boat",
        qwen3_encoder=Qwen3EncoderField(
            tokenizer=tok_id,
            text_encoder=enc_id,
            loras=[
                _lora_field("transformer-only", base, 0.7),
                _lora_field("zero", base, 0.0),
                _lora_field("applied", base, 0.35),
            ],
        ),
    ).invoke(ctx)
    assert _lora_entries(out) == [("applied", 0.35, "text_encoder")]


def test_sd3_text_encoder_records_only_applied_loras(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeClip(_TinyEncoder):
        def forward(self, *args, **kwargs):
            return SimpleNamespace(
                pooler_output=torch.zeros(1, HIDDEN),
                hidden_states=[torch.zeros(1, 4, HIDDEN), torch.zeros(1, 4, HIDDEN)],
            )

    class _FakeClipTok:
        def __call__(self, *args, **kwargs):
            return SimpleNamespace(input_ids=torch.zeros(1, 4, dtype=torch.long))

    clip_l = _FakeClip()
    clip_g = _FakeClip()
    apply_custom_layers_to_model(clip_l)
    apply_custom_layers_to_model(clip_g)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.sd3_text_encoder.CLIPTextModel", _FakeClip)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.sd3_text_encoder.CLIPTokenizer", _FakeClipTok)

    base = BaseModelType.StableDiffusion3
    l_id = _model_id("clip-l", base, ModelType.CLIPEmbed)
    g_id = _model_id("clip-g", base, ModelType.CLIPEmbed)
    tok_id = _model_id("tok", base, ModelType.Main)
    patches = {
        "transformer-only": _make_patch(f"{SD3_LORA_TRANSFORMER_PREFIX}proj"),
        "clip-l-zero": _make_patch(f"{SD3_LORA_CLIP_L_PREFIX}proj"),
        "clip-l-only": _make_patch(f"{SD3_LORA_CLIP_L_PREFIX}proj"),
        "clip-g-only": _make_patch(f"{SD3_LORA_CLIP_G_PREFIX}proj"),
    }
    ctx = _make_context(
        {
            "clip-l": _loaded_model(clip_l, base=base),
            "clip-g": _loaded_model(clip_g, base=base),
            "tok": _loaded_model(_FakeClipTok(), base=base),
        },
        patches,
    )

    out = Sd3TextEncoderInvocation(
        prompt="a bridge",
        clip_l=CLIPField(
            tokenizer=tok_id,
            text_encoder=l_id,
            skipped_layers=0,
            loras=[
                _lora_field("transformer-only", base, 0.9),
                _lora_field("clip-l-zero", base, 0.0),
                _lora_field("clip-g-only", base, 0.5),
                _lora_field("clip-l-only", base, 0.6),
            ],
        ),
        clip_g=CLIPField(
            tokenizer=tok_id,
            text_encoder=g_id,
            skipped_layers=0,
            loras=[
                _lora_field("clip-l-only", base, 0.6),
                _lora_field("clip-g-only", base, 0.4),
            ],
        ),
    ).invoke(ctx)
    assert _lora_entries(out) == [
        ("clip-l-only", 0.6, "text_encoder_1"),
        ("clip-g-only", 0.4, "text_encoder_2"),
    ]


def test_flux2_dev_text_encoder_records_only_applied_loras(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeMistral(_TinyEncoder):
        def forward(self, *args, **kwargs):
            return SimpleNamespace(hidden_states=[torch.zeros(1, 4, HIDDEN)] * 31)

    def _fake_proc(**kwargs):
        return {"input_ids": torch.zeros(1, 4, dtype=torch.long), "attention_mask": torch.ones(1, 4, dtype=torch.long)}

    enc = _FakeMistral()
    apply_custom_layers_to_model(enc)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.flux2_dev_text_encoder.PreTrainedModel", _FakeMistral)

    base = BaseModelType.Flux2
    enc_id = _model_id("mistral", base, ModelType.MistralEncoder)
    tok_id = _model_id("tok", base, ModelType.Main)
    patches = {
        "transformer-only": _make_patch(f"{FLUX_LORA_TRANSFORMER_PREFIX}proj"),
        "zero": _make_patch(f"{FLUX_LORA_T5_PREFIX}proj"),
        "applied": _make_patch(f"{FLUX_LORA_T5_PREFIX}proj"),
    }
    ctx = _make_context(
        {"mistral": _loaded_model(enc, base=base), "tok": _loaded_model(_fake_proc, base=base)}, patches
    )

    out = Flux2DevTextEncoderInvocation(
        prompt="a canyon",
        mistral_encoder=MistralEncoderField(
            tokenizer=tok_id,
            text_encoder=enc_id,
            loras=[
                _lora_field("transformer-only", base, 0.8),
                _lora_field("zero", base, 0.0),
                _lora_field("applied", base, 0.55),
            ],
        ),
    ).invoke(ctx)
    assert _lora_entries(out) == [("applied", 0.55, "text_encoder")]


def test_flux2_klein_text_encoder_records_only_applied_loras(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeQwen3(_TinyEncoder):
        def forward(self, *args, **kwargs):
            return SimpleNamespace(hidden_states=[torch.zeros(1, 4, HIDDEN)] * 28)

    class _FakeTok:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, *args, **kwargs):
            return {
                "input_ids": torch.zeros(1, 4, dtype=torch.long),
                "attention_mask": torch.ones(1, 4, dtype=torch.long),
            }

    enc = _FakeQwen3()
    apply_custom_layers_to_model(enc)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.flux2_klein_text_encoder.PreTrainedModel", _FakeQwen3)
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.flux2_klein_text_encoder.PreTrainedTokenizerBase", _FakeTok
    )

    base = BaseModelType.Flux2
    enc_id = _model_id("klein-enc", base, ModelType.Qwen3Encoder)
    tok_id = _model_id("tok", base, ModelType.Main)
    patches = {
        "transformer-only": _make_patch(f"{FLUX_LORA_TRANSFORMER_PREFIX}proj"),
        "zero": _make_patch(f"{FLUX_LORA_T5_PREFIX}proj"),
        "applied": _make_patch(f"{FLUX_LORA_T5_PREFIX}proj"),
    }
    ctx = _make_context(
        {"klein-enc": _loaded_model(enc, base=base), "tok": _loaded_model(_FakeTok(), base=base)}, patches
    )

    out = Flux2KleinTextEncoderInvocation(
        prompt="a glacier",
        qwen3_encoder=Qwen3EncoderField(
            tokenizer=tok_id,
            text_encoder=enc_id,
            loras=[
                _lora_field("transformer-only", base, 0.8),
                _lora_field("zero", base, 0.0),
                _lora_field("applied", base, 0.45),
            ],
        ),
    ).invoke(ctx)
    assert _lora_entries(out) == [("applied", 0.45, "text_encoder")]


def test_anima_text_encoder_records_only_applied_loras(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeQwen3(_TinyEncoder):
        def forward(self, *args, **kwargs):
            return SimpleNamespace(hidden_states=[torch.zeros(1, 4, HIDDEN)])

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(
                input_ids=torch.zeros(1, 4, dtype=torch.long),
                attention_mask=torch.ones(1, 4, dtype=torch.long),
            )

    enc = _FakeQwen3()
    apply_custom_layers_to_model(enc)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.anima_text_encoder.PreTrainedModel", _FakeQwen3)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.anima_text_encoder.PreTrainedTokenizerBase", _FakeTok)
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.anima_text_encoder.load_bundled_t5_tokenizer",
        lambda: (lambda *a, **k: SimpleNamespace(input_ids=torch.zeros(1, 4, dtype=torch.long))),
    )

    base = BaseModelType.Anima
    enc_id = _model_id("anima-enc", base, ModelType.Qwen3Encoder)
    tok_id = _model_id("tok", base, ModelType.Main)
    patches = {
        "transformer-only": _make_patch(f"{ANIMA_LORA_TRANSFORMER_PREFIX}proj"),
        "zero": _make_patch(f"{ANIMA_LORA_QWEN3_PREFIX}proj"),
        "applied": _make_patch(f"{ANIMA_LORA_QWEN3_PREFIX}proj"),
    }
    ctx = _make_context(
        {"anima-enc": _loaded_model(enc, base=base), "tok": _loaded_model(_FakeTok(), base=base)}, patches
    )

    out = AnimaTextEncoderInvocation(
        prompt="a skyline",
        qwen3_encoder=Qwen3EncoderField(
            tokenizer=tok_id,
            text_encoder=enc_id,
            loras=[
                _lora_field("transformer-only", base, 0.8),
                _lora_field("zero", base, 0.0),
                _lora_field("applied", base, 0.75),
            ],
        ),
    ).invoke(ctx)
    assert _lora_entries(out) == [("applied", 0.75, "text_encoder")]


def test_compel_invocations_record_only_applied_loras(monkeypatch: pytest.MonkeyPatch) -> None:
    @contextmanager
    def _dummy_load_ti(*args, **kwargs):
        yield []

    @contextmanager
    def _dummy_clip_skip(*args, **kwargs):
        yield

    @contextmanager
    def _dummy_ti(tok, *_args, **_kwargs):
        yield tok, MagicMock()

    mock_compel = MagicMock()
    mock_compel.build_conditioning_tensor_for_conjunction.return_value = (torch.zeros(1, 4, HIDDEN), None)
    mock_compel.conditioning_provider.get_pooled_embeddings.return_value = torch.zeros(1, HIDDEN)
    mock_compel_cls = MagicMock(return_value=mock_compel)
    mock_compel_cls.parse_prompt_string.return_value = MagicMock()

    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.Compel", mock_compel_cls)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.load_textual_inversions", _dummy_load_ti)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.ModelPatcher.apply_clip_skip", _dummy_clip_skip)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.ModelPatcher.apply_ti", _dummy_ti)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.CLIPTextModel", _TinyEncoder)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.CLIPTextModelWithProjection", _TinyEncoder)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.CLIPTokenizer", object)

    enc1 = _TinyEncoder()
    enc2 = _TinyEncoder()
    apply_custom_layers_to_model(enc1)
    apply_custom_layers_to_model(enc2)

    base = BaseModelType.StableDiffusionXL
    clip1_id = _model_id("clip1", base, ModelType.CLIPEmbed)
    clip2_id = _model_id("clip2", base, ModelType.CLIPEmbed)
    tok_id = _model_id("tok", base, ModelType.Main)
    patches = {
        "unet-only": _make_patch("lora_unet_proj"),
        "te-zero": _make_patch("lora_te_proj"),
        "te-applied": _make_patch("lora_te_proj"),
        "te1-applied": _make_patch("lora_te1_proj"),
        "te2-applied": _make_patch("lora_te2_proj"),
    }
    ctx = _make_context(
        {
            "clip1": _loaded_model(enc1, base=base),
            "clip2": _loaded_model(enc2, base=base),
            "tok": _loaded_model(object(), base=base),
        },
        patches,
    )

    sd1_out = CompelInvocation(
        prompt="a meadow",
        clip=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip1_id,
            skipped_layers=0,
            loras=[
                _lora_field("unet-only", base, 0.9),
                _lora_field("te-zero", base, 0.0),
                _lora_field("te-applied", base, 0.5),
            ],
        ),
    ).invoke(ctx)
    assert _lora_entries(sd1_out) == [("te-applied", 0.5, "text_encoder")]

    sdxl_out = SDXLCompelPromptInvocation(
        prompt="a meadow",
        style="painterly",
        clip=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip1_id,
            skipped_layers=0,
            loras=[
                _lora_field("unet-only", base, 0.9),
                _lora_field("te2-applied", base, 0.4),
                _lora_field("te1-applied", base, 0.6),
            ],
        ),
        clip2=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip2_id,
            skipped_layers=0,
            loras=[
                _lora_field("te1-applied", base, 0.6),
                _lora_field("te2-applied", base, 0.4),
            ],
        ),
    ).invoke(ctx)
    assert _lora_entries(sdxl_out) == [
        ("te1-applied", 0.6, "text_encoder_1"),
        ("te2-applied", 0.4, "text_encoder_2"),
    ]

    refiner_out = SDXLRefinerCompelPromptInvocation(
        style="crisp",
        clip2=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip2_id,
            skipped_layers=0,
            loras=[_lora_field("te2-applied", base, 0.7)],
        ),
    ).invoke(ctx)
    assert refiner_out.conditioning.loras is None

    # SDXLRefinerCompelPromptInvocation only takes clip2, so any applied LoRA must be tagged text_encoder_2.
    def _fake_refiner_run(self, _ctx, clip_field, *_args, **_kwargs):
        with track_patch_candidates() as on_applied:
            assert on_applied is not None
            for idx, lora in enumerate(clip_field.loras):
                record_candidate_lora(lora)
                on_applied(idx)
        return torch.zeros(1, 4, HIDDEN), torch.zeros(1, HIDDEN)

    monkeypatch.setattr(SDXLRefinerCompelPromptInvocation, "run_clip_compel", _fake_refiner_run)
    refiner_applied_out = SDXLRefinerCompelPromptInvocation(
        style="crisp",
        clip2=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip2_id,
            skipped_layers=0,
            loras=[_lora_field("te2-applied", base, 0.7)],
        ),
    ).invoke(ctx)
    assert _lora_entries(refiner_applied_out) == [("te2-applied", 0.7, "text_encoder_2")]


def test_sdxl_split_clip_loras_round_trip_through_denoise_metadata_and_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real LayerPatcher -> SDXLCompelPromptInvocation -> DenoiseLatentsInvocation._build_metadata() ->
    MetadataToSDXLLorasInvocation round-trip preserves distinct CLIP 1 and CLIP 2 LoRA weights and routing."""
    from invokeai.app.invocations.metadata_linked import MetadataToSDXLLorasInvocation
    from invokeai.app.invocations.model import UNetField
    from invokeai.app.invocations.sd.denoise_latents import DenoiseLatentsInvocation

    @contextmanager
    def _dummy_load_ti(*args, **kwargs):
        yield []

    @contextmanager
    def _dummy_clip_skip(*args, **kwargs):
        yield

    @contextmanager
    def _dummy_ti(tok, *_args, **_kwargs):
        yield tok, MagicMock()

    mock_compel = MagicMock()
    mock_compel.build_conditioning_tensor_for_conjunction.return_value = (torch.zeros(1, 4, HIDDEN), None)
    mock_compel.conditioning_provider.get_pooled_embeddings.return_value = torch.zeros(1, HIDDEN)
    mock_compel_cls = MagicMock(return_value=mock_compel)
    mock_compel_cls.parse_prompt_string.return_value = MagicMock()

    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.Compel", mock_compel_cls)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.load_textual_inversions", _dummy_load_ti)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.ModelPatcher.apply_clip_skip", _dummy_clip_skip)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.ModelPatcher.apply_ti", _dummy_ti)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.CLIPTextModel", _TinyEncoder)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.CLIPTextModelWithProjection", _TinyEncoder)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.compel.CLIPTokenizer", object)

    enc1 = _TinyEncoder()
    enc2 = _TinyEncoder()
    apply_custom_layers_to_model(enc1)
    apply_custom_layers_to_model(enc2)

    base = BaseModelType.StableDiffusionXL
    clip1_id = _model_id("clip1", base, ModelType.CLIPEmbed)
    clip2_id = _model_id("clip2", base, ModelType.CLIPEmbed)
    tok_id = _model_id("tok", base, ModelType.Main)
    unet_id = _model_id("unet", base, ModelType.Main)
    dual_lora_id = _model_id("dual-te-lora", base, ModelType.LoRA)

    # Single LoRA containing layers for BOTH CLIP 1 (lora_te1_) and CLIP 2 (lora_te2_).
    layer = LoRALayer(
        up=torch.ones(HIDDEN, RANK, dtype=torch.float32),
        mid=None,
        down=torch.ones(RANK, HIDDEN, dtype=torch.float32),
        alpha=None,
        bias=None,
    )
    dual_patch = ModelPatchRaw({"lora_te1_proj": layer, "lora_te2_proj": layer})

    ctx = _make_context(
        {
            "clip1": _loaded_model(enc1, base=base),
            "clip2": _loaded_model(enc2, base=base),
            "tok": _loaded_model(object(), base=base),
        },
        {dual_lora_id.key: dual_patch},
    )
    ctx.models.exists.side_effect = lambda k: k == dual_lora_id.key
    orig_get_config = ctx.models.get_config.side_effect
    ctx.models.get_config.side_effect = lambda k: (
        dual_lora_id
        if k == dual_lora_id.key
        else (orig_get_config(k) if orig_get_config else SimpleNamespace(format=ModelFormat.Diffusers))
    )

    # Case A: Same LoRA at 0.4 on CLIP 1 and 0.8 on CLIP 2.
    cond_a = SDXLCompelPromptInvocation(
        prompt="a castle",
        style="oil painting",
        clip=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip1_id,
            skipped_layers=0,
            loras=[LoRAField(lora=dual_lora_id, weight=0.4)],
        ),
        clip2=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip2_id,
            skipped_layers=0,
            loras=[LoRAField(lora=dual_lora_id, weight=0.8)],
        ),
    ).invoke(ctx)
    assert _lora_entries(cond_a) == [
        ("dual-te-lora", 0.4, "text_encoder_1"),
        ("dual-te-lora", 0.8, "text_encoder_2"),
    ]

    md_a = DenoiseLatentsInvocation(
        positive_conditioning=cond_a.conditioning,
        negative_conditioning=cond_a.conditioning,
        unet=UNetField(unet=unet_id, scheduler=unet_id, loras=[]),
    )._build_metadata(1024, 1024, ctx)

    restored_a = MetadataToSDXLLorasInvocation(
        metadata=md_a,
        unet=UNetField(unet=unet_id, scheduler=unet_id, loras=[]),
        clip=CLIPField(tokenizer=tok_id, text_encoder=clip1_id, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=tok_id, text_encoder=clip2_id, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert restored_a.unet is not None and restored_a.unet.loras == []
    assert restored_a.clip is not None
    assert restored_a.clip2 is not None
    assert [(x.lora.key, x.weight) for x in restored_a.clip.loras] == [("dual-te-lora", 0.4)]
    assert [(x.lora.key, x.weight) for x in restored_a.clip2.loras] == [("dual-te-lora", 0.8)]

    # Case B: Same LoRA wired ONLY on CLIP 1 (0.4).
    cond_b = SDXLCompelPromptInvocation(
        prompt="a castle",
        style="oil painting",
        clip=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip1_id,
            skipped_layers=0,
            loras=[LoRAField(lora=dual_lora_id, weight=0.4)],
        ),
        clip2=CLIPField(
            tokenizer=tok_id,
            text_encoder=clip2_id,
            skipped_layers=0,
            loras=[],
        ),
    ).invoke(ctx)
    assert _lora_entries(cond_b) == [("dual-te-lora", 0.4, "text_encoder_1")]

    md_b = DenoiseLatentsInvocation(
        positive_conditioning=cond_b.conditioning,
        negative_conditioning=cond_b.conditioning,
        unet=UNetField(unet=unet_id, scheduler=unet_id, loras=[]),
    )._build_metadata(1024, 1024, ctx)

    restored_b = MetadataToSDXLLorasInvocation(
        metadata=md_b,
        unet=UNetField(unet=unet_id, scheduler=unet_id, loras=[]),
        clip=CLIPField(tokenizer=tok_id, text_encoder=clip1_id, skipped_layers=0, loras=[]),
        clip2=CLIPField(tokenizer=tok_id, text_encoder=clip2_id, skipped_layers=0, loras=[]),
    ).invoke(ctx)
    assert restored_b.unet is not None and restored_b.unet.loras == []
    assert restored_b.clip is not None
    assert restored_b.clip2 is not None
    assert [(x.lora.key, x.weight) for x in restored_b.clip.loras] == [("dual-te-lora", 0.4)]
    assert restored_b.clip2.loras == []
    ctx.logger.warning.assert_not_called()


def test_sd3_mixed_adapter_withheld_encoder_stays_distinct_through_denoise_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real LayerPatcher -> Sd3TextEncoderInvocation -> SD3DenoiseInvocation._build_metadata() keeps
    withheld CLIP-L / CLIP-G cases distinct instead of collapsing to untargeted."""
    from invokeai.app.invocations.model import TransformerField
    from invokeai.app.invocations.sd3.sd3_denoise import SD3DenoiseInvocation

    class _FakeClip(_TinyEncoder):
        def forward(self, *args, **kwargs):
            return SimpleNamespace(
                pooler_output=torch.zeros(1, HIDDEN),
                hidden_states=[torch.zeros(1, 4, HIDDEN), torch.zeros(1, 4, HIDDEN)],
            )

    class _FakeClipTok:
        def __call__(self, *args, **kwargs):
            return SimpleNamespace(input_ids=torch.zeros(1, 4, dtype=torch.long))

    clip_l = _FakeClip()
    clip_g = _FakeClip()
    apply_custom_layers_to_model(clip_l)
    apply_custom_layers_to_model(clip_g)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.sd3_text_encoder.CLIPTextModel", _FakeClip)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.sd3_text_encoder.CLIPTokenizer", _FakeClipTok)

    base = BaseModelType.StableDiffusion3
    tf_id = _model_id("sd3-tf", base, ModelType.Main)
    l_id = _model_id("clip-l", base, ModelType.CLIPEmbed)
    g_id = _model_id("clip-g", base, ModelType.CLIPEmbed)
    tok_id = _model_id("tok", base, ModelType.Main)
    lora_id = _model_id("mixed-sd3-lora", base, ModelType.LoRA)
    mixed_layer = LoRALayer(
        up=torch.ones(HIDDEN, RANK, dtype=torch.float32),
        mid=None,
        down=torch.ones(RANK, HIDDEN, dtype=torch.float32),
        alpha=None,
        bias=None,
    )
    mixed_patch = ModelPatchRaw(
        {
            f"{SD3_LORA_TRANSFORMER_PREFIX}proj": mixed_layer,
            f"{SD3_LORA_CLIP_L_PREFIX}proj": mixed_layer,
            f"{SD3_LORA_CLIP_G_PREFIX}proj": mixed_layer,
        }
    )
    ctx = _make_context(
        {
            "clip-l": _loaded_model(clip_l, base=base),
            "clip-g": _loaded_model(clip_g, base=base),
            "tok": _loaded_model(_FakeClipTok(), base=base),
        },
        {lora_id.key: mixed_patch},
    )

    lora_field = LoRAField(lora=lora_id, weight=0.7)
    tf_field = TransformerField(transformer=tf_id, loras=[lora_field])

    def _run_case(clip_l_loras: list[LoRAField], clip_g_loras: list[LoRAField]):
        cond = Sd3TextEncoderInvocation(
            prompt="a lighthouse",
            clip_l=CLIPField(tokenizer=tok_id, text_encoder=l_id, skipped_layers=0, loras=clip_l_loras),
            clip_g=CLIPField(tokenizer=tok_id, text_encoder=g_id, skipped_layers=0, loras=clip_g_loras),
        ).invoke(ctx)
        md = (
            SD3DenoiseInvocation.model_construct(
                latents=None,
                noise=None,
                denoising_start=0.0,
                denoising_end=1.0,
                width=1024,
                height=1024,
                transformer=tf_field,
                positive_conditioning=cond.conditioning,
                negative_conditioning=None,
                cfg_scale=1.0,
                steps=20,
                seed=1,
                metadata=None,
            )
            ._build_metadata()
            .root
        )
        return _lora_entries(cond), [(e["model"]["key"], e["weight"], e.get("target")) for e in md["loras"]]

    # Withhold clip_l (only clip_g patched -> text_encoder_2)
    cond_no_l, md_no_l = _run_case([], [lora_field])
    assert cond_no_l == [("mixed-sd3-lora", 0.7, "text_encoder_2")]
    assert md_no_l == [("mixed-sd3-lora", 0.7, "transformer"), ("mixed-sd3-lora", 0.7, "text_encoder_2")]

    # Withhold clip_g (only clip_l patched -> text_encoder_1)
    cond_no_g, md_no_g = _run_case([lora_field], [])
    assert cond_no_g == [("mixed-sd3-lora", 0.7, "text_encoder_1")]
    assert md_no_g == [("mixed-sd3-lora", 0.7, "transformer"), ("mixed-sd3-lora", 0.7, "text_encoder_1")]

    # Both patched -> transformer + text_encoder_1 + text_encoder_2 collapses to untargeted
    cond_both, md_both = _run_case([lora_field], [lora_field])
    assert cond_both == [("mixed-sd3-lora", 0.7, "text_encoder_1"), ("mixed-sd3-lora", 0.7, "text_encoder_2")]
    assert md_both == [("mixed-sd3-lora", 0.7, None)]


def test_flux_mixed_adapter_withheld_encoder_stays_distinct_through_denoise_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real LayerPatcher -> FluxTextEncoderInvocation -> FluxDenoiseInvocation._build_metadata() keeps
    withheld CLIP / T5 cases distinct instead of collapsing to untargeted."""
    from invokeai.app.invocations.flux.flux_denoise import FluxDenoiseInvocation
    from invokeai.app.invocations.model import TransformerField

    t5_enc = _TinyEncoder()
    clip_enc = _TinyEncoder()
    apply_custom_layers_to_model(t5_enc)
    apply_custom_layers_to_model(clip_enc)

    monkeypatch.setattr("invokeai.app.invocations.text_encoder.flux_text_encoder.T5EncoderModel", _TinyEncoder)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.flux_text_encoder.CLIPTextModel", _TinyEncoder)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.flux_text_encoder.T5Tokenizer", object)
    monkeypatch.setattr("invokeai.app.invocations.text_encoder.flux_text_encoder.CLIPTokenizer", object)
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.flux_text_encoder.HFEncoder",
        lambda *a, **k: (lambda _prompt: torch.zeros(1, 4, HIDDEN)),
    )

    base = BaseModelType.Flux
    tf_id = _model_id("flux-tf", base, ModelType.Main)
    t5_id = _model_id("t5", base, ModelType.T5Encoder)
    clip_id = _model_id("clip", base, ModelType.CLIPEmbed)
    tok_id = _model_id("tok", base, ModelType.Main)
    lora_id = _model_id("mixed-flux-lora", base, ModelType.LoRA)
    mixed_layer = LoRALayer(
        up=torch.ones(HIDDEN, RANK, dtype=torch.float32),
        mid=None,
        down=torch.ones(RANK, HIDDEN, dtype=torch.float32),
        alpha=None,
        bias=None,
    )
    mixed_patch = ModelPatchRaw(
        {
            f"{FLUX_LORA_TRANSFORMER_PREFIX}proj": mixed_layer,
            f"{FLUX_LORA_CLIP_PREFIX}proj": mixed_layer,
            f"{FLUX_LORA_T5_PREFIX}proj": mixed_layer,
        }
    )
    ctx = _make_context(
        {
            "t5": _loaded_model(t5_enc, model_format=ModelFormat.T5Encoder, base=base),
            "clip": _loaded_model(clip_enc, model_format=ModelFormat.Diffusers, base=base),
            "tok": _loaded_model(object(), base=base),
        },
        {lora_id.key: mixed_patch},
    )

    lora_field = LoRAField(lora=lora_id, weight=0.6)
    tf_field = TransformerField(transformer=tf_id, loras=[lora_field])

    def _run_case(clip_loras: list[LoRAField], t5_loras: list[LoRAField]):
        cond = FluxTextEncoderInvocation(
            prompt="a harbor",
            t5_max_seq_len=256,
            t5_encoder=T5EncoderField(tokenizer=tok_id, text_encoder=t5_id, loras=t5_loras),
            clip=CLIPField(tokenizer=tok_id, text_encoder=clip_id, skipped_layers=0, loras=clip_loras),
        ).invoke(ctx)
        md = (
            FluxDenoiseInvocation.model_construct(
                latents=None,
                noise=None,
                add_noise=True,
                denoising_start=0.0,
                denoising_end=1.0,
                width=1024,
                height=1024,
                num_steps=20,
                scheduler="euler",
                guidance=3.5,
                cfg_scale=1.0,
                cfg_scale_start_step=0,
                cfg_scale_end_step=-1,
                seed=1,
                dype_preset="off",
                dype_scale=None,
                dype_exponent=None,
                transformer=tf_field,
                positive_text_conditioning=cond.conditioning,
                negative_text_conditioning=None,
                control_lora=None,
                control=None,
                controlnet_vae=None,
                ip_adapter=None,
                metadata=None,
            )
            ._build_metadata()
            .root
        )
        return _lora_entries(cond), [(e["model"]["key"], e["weight"], e.get("target")) for e in md["loras"]]

    # Withhold clip (only t5_encoder patched -> text_encoder_2)
    cond_no_clip, md_no_clip = _run_case([], [lora_field])
    assert cond_no_clip == [("mixed-flux-lora", 0.6, "text_encoder_2")]
    assert md_no_clip == [("mixed-flux-lora", 0.6, "transformer"), ("mixed-flux-lora", 0.6, "text_encoder_2")]

    # Withhold t5_encoder (only clip patched -> text_encoder_1)
    cond_no_t5, md_no_t5 = _run_case([lora_field], [])
    assert cond_no_t5 == [("mixed-flux-lora", 0.6, "text_encoder_1")]
    assert md_no_t5 == [("mixed-flux-lora", 0.6, "transformer"), ("mixed-flux-lora", 0.6, "text_encoder_1")]

    # Both patched -> transformer + text_encoder_2 + text_encoder_1 collapses to untargeted
    cond_both, md_both = _run_case([lora_field], [lora_field])
    assert cond_both == [("mixed-flux-lora", 0.6, "text_encoder_2"), ("mixed-flux-lora", 0.6, "text_encoder_1")]
    assert md_both == [("mixed-flux-lora", 0.6, None)]
