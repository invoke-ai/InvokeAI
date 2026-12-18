"""MiniMax-H3-Image prompt node: the reference images reach the vision tower in order and are recorded by name."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.model import MiniMaxH3TextEncoderField, ModelIdentifierField
from invokeai.app.invocations.text_encoder import minimax_h3_image_text_encoder as node_module
from invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder import MiniMaxH3ImageTextEncoderInvocation
from invokeai.backend.minimax_h3_image.constants import IMAGE_TAG, MAX_REFERENCES, TEXT_TAG, VISION_SHORT_EDGE
from invokeai.backend.minimax_h3_image.text_conditioning import Presentation
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import MiniMaxH3ImageConditioningInfo


class _Info:
    compute_device = torch.device("cpu")

    def __init__(self, name: str, events: list[str]) -> None:
        self.name, self.events = name, events
        self.model = torch.nn.Linear(1, 1)

    @contextmanager
    def model_on_device(self, working_mem_bytes: int | None = None):
        self.events.append(f"lock {self.name}")
        if working_mem_bytes is not None:
            self.events.append(f"working_mem {working_mem_bytes}")
        yield None, torch.nn.Linear(1, 1)


def _encoder_field() -> MiniMaxH3TextEncoderField:
    def part(submodel: SubModelType) -> ModelIdentifierField:
        return ModelIdentifierField(
            key="enc",
            hash="h",
            name="enc",
            base=BaseModelType.MiniMaxH3,
            type=ModelType.Qwen3VLEncoder,
            submodel_type=submodel,
        )

    return MiniMaxH3TextEncoderField(
        tokenizer=part(SubModelType.Tokenizer),
        processor=part(SubModelType.Processor),
        text_encoder=part(SubModelType.TextEncoder),
    )


def _context(images: dict[str, Image.Image], events: list[str], saved: list):
    return SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda name: images[name]),
        models=SimpleNamespace(load=lambda identifier: _Info(identifier.submodel_type.value, events)),
        util=SimpleNamespace(signal_progress=lambda _message: None),
        conditioning=SimpleNamespace(save=lambda data: saved.append(data) or "cond"),
    )


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Stands in for the 32B conditioner, whose layout `tests/backend/minimax_h3_image/test_text_conditioning.py`
    pins: records what the node hands over and returns one row per reference plus the prompt."""
    calls: list[dict] = []

    def build_request_presentation(_tokenizer, _processor, prompt, vision_images):
        calls.append({"vision_images": vision_images, "prompt": prompt})
        tags = [IMAGE_TAG] * len(vision_images) + [TEXT_TAG]
        # Each reference contributes 1000 tokens and 4000 vision patches.
        return Presentation([0] * (1000 * len(vision_images) + 1), tags, None, 4000 * len(vision_images))

    def encode_presentation(_text_encoder, _processor, presentation, _device):
        tags = presentation.token_tags
        return torch.zeros(1, len(tags), 4), torch.tensor(tags)

    monkeypatch.setattr(node_module, "build_request_presentation", build_request_presentation)
    monkeypatch.setattr(node_module, "encode_presentation", encode_presentation)
    monkeypatch.setattr(node_module, "get_effective_device", lambda _model: torch.device("cpu"))
    return calls


def test_references_reach_the_vision_tower_in_order_and_are_recorded_by_name(seen) -> None:
    images = {
        "wide": Image.new("RGB", (96, 64), "red"),
        "tall": Image.new("RGBA", (64, 128), "blue"),
    }
    events: list[str] = []
    saved: list = []
    node = MiniMaxH3ImageTextEncoderInvocation(
        id="n",
        prompt="a fox",
        text_encoder=_encoder_field(),
        reference_images=[ImageField(image_name="tall"), ImageField(image_name="wide")],
    )

    output = node.invoke(_context(images, events, saved))

    assert output.conditioning.conditioning_name == "cond"
    info = saved[0].conditionings[0]
    assert isinstance(info, MiniMaxH3ImageConditioningInfo)
    assert info.reference_image_names == ("tall", "wide")
    assert info.prompt_embeds.device.type == "cpu"
    # Each reference is resized for the vision tower to a 1024 short edge, RGB, in the order given.
    sent = seen[0]["vision_images"]
    assert [(image.mode, min(image.size)) for image in sent] == [("RGB", VISION_SHORT_EDGE)] * 2
    assert sent[0].width < sent[0].height and sent[1].width > sent[1].height
    # The 32B encoder is locked first, so loading it does not evict the small tokenizer and processor.
    assert events[-2] == "lock text_encoder"


def test_a_text_to_image_prompt_records_no_references(seen) -> None:
    saved: list = []
    node = MiniMaxH3ImageTextEncoderInvocation(id="n", prompt="a fox", text_encoder=_encoder_field())

    node.invoke(_context({}, [], saved))

    assert saved[0].conditionings[0].reference_image_names == ()
    assert seen[0]["vision_images"] == []


def test_more_than_the_maximum_number_of_references_is_refused_before_anything_loads(seen) -> None:
    references = [ImageField(image_name=f"image-{index}") for index in range(MAX_REFERENCES + 1)]
    node = MiniMaxH3ImageTextEncoderInvocation(
        id="n", prompt="a fox", text_encoder=_encoder_field(), reference_images=references
    )
    events: list[str] = []

    with pytest.raises(ValueError, match=f"at most {MAX_REFERENCES}"):
        node.invoke(_context({}, events, []))

    assert events == [] and seen == []


def _reserved_working_memory(reference_names: list[str]) -> int:
    events: list[str] = []
    images = {name: Image.new("RGB", (96, 64), "red") for name in reference_names}
    node = MiniMaxH3ImageTextEncoderInvocation(
        id="n",
        prompt="a fox",
        text_encoder=_encoder_field(),
        reference_images=[ImageField(image_name=name) for name in reference_names],
    )
    node.invoke(_context(images, events, []))
    (reservation,) = [event for event in events if event.startswith("working_mem ")]
    return int(reservation.split()[1])


def test_the_text_encoder_lock_reserves_working_memory_that_grows_with_the_references(seen) -> None:
    none, one, three = (_reserved_working_memory(names) for names in ([], ["a"], ["a", "b", "c"]))

    assert 0 < none < one < three
