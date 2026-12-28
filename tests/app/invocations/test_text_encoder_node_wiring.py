"""What each text encoder node tells the helper and its own encode: the device for the inputs, the patch dtype where
the node states one, and what it refuses before anything is locked."""

import importlib
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers import BatchEncoding, CLIPTextModelWithProjection

from invokeai.backend.model_manager.taxonomy import ModelFormat
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.util.devices import TorchDevice

NODES = "invokeai.app.invocations.text_encoder."
# "meta" stands in for an accelerator; the weights stay in RAM.
ACCELERATOR = torch.device("meta")


class _Reached(Exception):
    def __init__(self, value: object = None) -> None:
        self.value = value


class _Encoder(torch.nn.Module):
    dtype = torch.float32
    device = torch.device("cpu")

    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)
        self.config = SimpleNamespace(max_position_embeddings=4, hidden_size=8)

    @property
    def model(self):  # Qwen2.5-VL runs its inner model
        return self

    def forward(self, input_ids=None, *args, **kwargs):
        raise _Reached(input_ids.device)


class _Tokenizer:
    pad_token_id = eos_token_id = bos_token_id = model_max_length = 4
    padding_side = "right"

    def __call__(self, *args, **kwargs):
        ids = torch.zeros(1, 80, dtype=torch.long)
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def apply_chat_template(self, *args, **kwargs):
        return "a prompt"

    def encode(self, *args, **kwargs):
        return [1, 2, 3]


class _Loaded:
    def __init__(self, model: object) -> None:
        self.model = model
        self.compute_device = ACCELERATOR
        self.config = SimpleNamespace(format=ModelFormat.Checkpoint, base="sd-1", name="enc")
        self.temporary_host_allocation = None

    @contextmanager
    def model_on_device(self, working_mem_bytes=None):
        yield None, self.model


def _field() -> SimpleNamespace:
    def part(name: str) -> SimpleNamespace:
        return SimpleNamespace(part=name, model_copy=lambda update: SimpleNamespace(part=str(update)))

    parts = {name: part(name) for name in ("text_encoder", "tokenizer", "processor", "connectors")}
    return SimpleNamespace(loras=[], skipped_layers=0, vision_tower=None, **parts)


def _record_device(position: int | None) -> Callable[..., None]:
    """Stands in for a backend encode function and reports the device it was handed."""

    def record(*args, **kwargs):
        raise _Reached(kwargs["device"] if position is None else args[position])

    return record


def _build(monkeypatch: pytest.MonkeyPatch, module_name: str, class_name: str, field: str, **inputs):
    """The node with a tiny encoder behind it, and the context it loads from."""
    module = importlib.import_module(NODES + module_name)
    for checked in (
        "PreTrainedModel",
        "PreTrainedTokenizerBase",
        "PreTrainedTokenizerFast",
        "GlmModel",
        "T5EncoderModel",
        "T5Tokenizer",
        "CLIPTextModel",
        "CLIPTextModelWithProjection",
        "CLIPTokenizer",
    ):
        if hasattr(module, checked):
            monkeypatch.setattr(module, checked, object)
    monkeypatch.setattr("invokeai.backend.qwen3_5.qwen3_5_encoder.Qwen35Encoder", object)
    monkeypatch.setattr("transformers.Qwen2_5_VLForConditionalGeneration", object)
    monkeypatch.setattr("transformers.UMT5EncoderModel", object)
    context = MagicMock()
    context.models.load.side_effect = lambda identifier: _Loaded(
        _Encoder() if "text_encoder" in identifier.part else _Tokenizer()
    )
    defaults = {
        "prompt": "a prompt",
        "style": "",
        "references": None,
        "reference_images": [],
        "first_image": None,
        "last_image": None,
        "num_frames": None,
        "max_seq_len": 16,
        "t5_max_seq_len": 16,
        "max_sequence_length": 16,
        "quantization": "none",
        "mask": None,
        field: _field(),
    }
    node = getattr(module, class_name).model_construct(**{**defaults, **inputs})
    return module, node, context


# name: (module, node class, encoder field, how to encode, backend function taking the device and its position)
SITES = {
    "anima": ("anima_text_encoder", "Anima", "qwen3_encoder", lambda n, c: n._encode_prompt(c, []), None),
    "anima_qwen3_5": ("anima_text_encoder", "Anima", "qwen3_5_encoder", lambda n, c: n._encode_qwen3_5(c), None),
    "cogview4": ("cogview4_text_encoder", "CogView4", "glm_encoder", lambda n, c: n._glm_encode(c, 16), None),
    "sd1": ("compel", "Compel", "clip", lambda n, c: n.invoke(c), ("Compel", None)),
    "sdxl": ("compel", "SDXLCompelPrompt", "clip", lambda n, c: n.invoke(c), ("Compel", None)),
    "flux2_dev": (
        "flux2_dev_text_encoder",
        "Flux2Dev",
        "mistral_encoder",
        lambda n, c: n._encode_prompt(c, ExitStack(), []),
        None,
    ),
    "flux2_klein": (
        "flux2_klein_text_encoder",
        "Flux2Klein",
        "qwen3_encoder",
        lambda n, c: n._encode_prompt(c, ExitStack(), []),
        None,
    ),
    "flux3": (
        "flux3_text_encoder",
        "Flux3",
        "qwen3_vl_encoder",
        lambda n, c: n.invoke(c),
        ("encode_flux3_prompt", 3),
    ),
    "flux_t5": ("flux_text_encoder", "Flux", "t5_encoder", lambda n, c: n._t5_encode(c, []), ("HFEncoder", None)),
    "flux_clip": ("flux_text_encoder", "Flux", "clip", lambda n, c: n._clip_encode(c, []), ("HFEncoder", None)),
    "ideogram4": (
        "ideogram4_text_encoder",
        "Ideogram4",
        "qwen3_encoder",
        lambda n, c: n.invoke(c),
        ("encode_qwen3vl_prompt", None),
    ),
    "krea2_text": ("krea2_text_encoder", "Krea2", "qwen3_vl_encoder", lambda n, c: n._encode(c, []), None),
    "ltx2": (
        "ltx2_text_encoder",
        "LTX2",
        "text_encoder",
        lambda n, c: n._encode_with_tower(c, ["a prompt"]),
        ("encode_hidden_states", None),
    ),
    "minimax_h3": (
        "minimax_h3_text_encoder",
        "MiniMaxH3",
        "text_encoder",
        lambda n, c: n.invoke(c),
        ("encode_prompt", None),
    ),
    "minimax_h3_image": (
        "minimax_h3_image_text_encoder",
        "MiniMaxH3Image",
        "text_encoder",
        lambda n, c: n.invoke(c),
        ("encode_presentation", 3),
    ),
    "moss": (
        "moss_image_text_encoder",
        "MossImage",
        "qwen3_5_encoder",
        lambda n, c: n._encode(c),
        ("encode_moss_prompt", None),
    ),
    "qwen_image": (
        "qwen_image_text_encoder",
        "QwenImage",
        "qwen_vl_encoder",
        lambda n, c: n._encode(c, [], []),
        None,
    ),
    "qwen_image_2_1": (
        "qwen_image_2_1_text_encoder",
        "QwenImage21",
        "qwen3_vl_encoder",
        lambda n, c: n.invoke(c),
        ("encode_prompt", 3),
    ),
    "sd3_t5": ("sd3_text_encoder", "Sd3", "t5_encoder", lambda n, c: n._t5_encode(c, 16), None),
    "sd3_clip": ("sd3_text_encoder", "Sd3", "clip_l", lambda n, c: n._clip_encode(c, n.clip_l, "p", []), None),
    "wan": ("wan_text_encoder", "Wan", "wan_t5_encoder", lambda n, c: n._encode(c), None),
    "z_image": ("z_image_text_encoder", "ZImage", "qwen3_encoder", lambda n, c: n._encode_prompt(c, 16, []), None),
}


def _class_name(short: str) -> str:
    return f"{short}Invocation" if short.endswith(("Compel", "Prompt")) else f"{short}TextEncoderInvocation"


@pytest.mark.parametrize("name", SITES)
def test_the_inputs_go_to_the_compute_device_with_the_weights_in_ram(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name, short, field, encode, backend = SITES[name]
    module, node, context = _build(monkeypatch, module_name, _class_name(short), field)
    if name == "moss":
        monkeypatch.setattr(module.MossImageTextEncoderInvocation, "_raise_unless_qwen3_5_9b", lambda *_a: None)
    if name == "qwen_image":
        monkeypatch.setattr(module.QwenImageTextEncoderInvocation, "_build_processor", lambda *_a: _Tokenizer())
    if name == "qwen_image_2_1":
        monkeypatch.setattr(module, "sequence_length", lambda *_a: 4)
    if name == "minimax_h3_image":
        presentation = SimpleNamespace(token_ids=[0], num_vision_patches=0)
        monkeypatch.setattr(module, "build_request_presentation", lambda *_a: presentation)
    if name in ("sd1", "sdxl"):
        monkeypatch.setattr(module, "load_textual_inversions", lambda *_a: nullcontext([]))
        monkeypatch.setattr(module.ModelPatcher, "apply_clip_skip", lambda *_a: nullcontext())
        monkeypatch.setattr(module.ModelPatcher, "apply_ti", lambda tok, *_a, **_k: nullcontext((tok, None)))
    if backend:
        monkeypatch.setattr(module, backend[0], _record_device(backend[1]))

    with pytest.raises(_Reached) as reached:
        encode(node, context)

    assert reached.value.value == ACCELERATOR


def test_krea2_reference_images_go_to_the_compute_device(monkeypatch: pytest.MonkeyPatch) -> None:
    module, node, context = _build(
        monkeypatch,
        "krea2_text_encoder",
        "Krea2TextEncoderInvocation",
        "qwen3_vl_encoder",
        reference_images=[SimpleNamespace(image_name="ref")],
    )
    context.models.get_config.return_value = SimpleNamespace(format=ModelFormat.Checkpoint)
    monkeypatch.setattr(module, "prepare_vlm_reference", lambda image: image)
    ids = torch.zeros(1, 80, dtype=torch.long)
    monkeypatch.setattr(
        module,
        "tokenize_krea2_prompt_with_images",
        lambda *_a: {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
    )
    # The real encode runs; only lending the tower to the tiny encoder is left out.
    monkeypatch.setattr("invokeai.backend.krea2.text_encoding.attach_qwen3vl_visual_tower", lambda *_a: nullcontext())

    with pytest.raises(_Reached) as reached:
        node._encode(context, [])

    assert reached.value.value == ACCELERATOR


# The nodes whose sidecar patch dtype is not the one their model computes in.
STATED_DTYPE = ("anima", "flux2_dev", "flux2_klein", "krea2_text", "qwen_image", "z_image")


def _patch_dtype(monkeypatch: pytest.MonkeyPatch, name: str) -> torch.dtype:
    module_name, short, field, encode, _ = SITES[name]
    module, node, context = _build(monkeypatch, module_name, _class_name(short), field)
    if name == "qwen_image":
        monkeypatch.setattr(module.QwenImageTextEncoderInvocation, "_build_processor", lambda *_a: _Tokenizer())

    def record(**kwargs):
        raise _Reached(kwargs["dtype"])

    monkeypatch.setattr(LayerPatcher, "apply_smart_model_patches", record)
    with pytest.raises(_Reached) as reached:
        encode(node, context)
    return reached.value.value


@pytest.mark.parametrize("name", [n for n in STATED_DTYPE if n != "anima"])
def test_the_patch_dtype_is_what_the_device_supports(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # float64 is neither the tiny encoder's float32 nor what any real device answers.
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.float64)

    assert _patch_dtype(monkeypatch, name) == torch.float64


@pytest.mark.parametrize(("precision", "dtype"), [("float16", torch.float16), ("bfloat16", torch.bfloat16)])
def test_anima_patches_in_the_configured_precision(
    precision: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("invokeai.backend.util.devices.get_config", lambda: SimpleNamespace(precision=precision))

    assert _patch_dtype(monkeypatch, "anima") == dtype


def test_flux_refuses_a_clip_that_is_no_clip_l_before_locking(monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.app.invocations.text_encoder.flux_text_encoder import FluxTextEncoderInvocation

    locks: list[str] = []
    info = _Loaded(MagicMock(spec=CLIPTextModelWithProjection))
    info.model_on_device = lambda **_kwargs: locks.append("lock") or nullcontext((None, info.model))
    context = MagicMock()
    context.models.load.return_value = info
    node = FluxTextEncoderInvocation.model_construct(prompt="a prompt", clip=_field())

    with pytest.raises(ValueError, match="needs a CLIP-L"):
        node._clip_encode(context, [])

    assert locks == []
