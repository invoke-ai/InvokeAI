from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from invokeai.app.invocations.fields import ImageField, MiniMaxH3ReferenceMediaField, VideoField
from invokeai.app.invocations.model import MiniMaxH3TextEncoderField, ModelIdentifierField
from invokeai.app.invocations.text_encoder import minimax_h3_text_encoder as node_module
from invokeai.backend.minimax_h3 import text_conditioning
from invokeai.backend.minimax_h3.packing import MINIMAX_H3_TEXT_TAG, MINIMAX_H3_VIDEO_TAG
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear


@pytest.mark.parametrize("mode", ["text", "last-keyframe", "ref2va"])
def test_admits_encoder_with_exact_presentation_and_dequantization_budget(monkeypatch, mode):
    events = []
    saved = []
    prompt = "a fox"
    image_field = ImageField(image_name="frame")
    image = Image.new("RGB", (32, 32))
    options = {}
    expected_media_events = []
    expected_vision_events = []
    expected_ids = [10, 11]
    vision_positions = []
    patches = 0
    if mode == "last-keyframe":
        options = {"last_image": image_field}
        expected_media_events = ["read image"]
        expected_vision_events = ["process images"]
        expected_ids = [20, 30, 31, 31, 32, 10, 11]
        vision_positions = range(1, 5)
        patches = 8
    if mode == "ref2va":
        options = {
            "references": [
                MiniMaxH3ReferenceMediaField(video=VideoField(video_name="clip")),
                MiniMaxH3ReferenceMediaField(image=image_field, image_detail="match"),
                MiniMaxH3ReferenceMediaField(video=VideoField(video_name="sound"), video_conditioning="audio"),
            ],
            "num_frames": 25,
        }
        expected_media_events = ["decode video", "read image"]
        expected_vision_events = ["process images", "process videos"]
        expected_ids = [21, 22, 23, 30, 33, 33, 32, 24, 30, 33, 33, 32, 20, 30, 31, 31, 32, 25, 10, 11]
        vision_positions = [*range(3, 7), *range(8, 12), *range(13, 17)]
        patches = 8 + 16

    def read_image(name):
        assert name == "frame"
        events.append("read image")
        return image

    def decode_video(_context, reference, _span, num_frames):
        assert reference.video.video_name == "clip"
        assert num_frames == 25
        events.append("decode video")
        return np.zeros((25, 2, 2, 3), dtype=np.uint8)

    monkeypatch.setattr(node_module, "_ResolvedVideoRange", lambda *_args: None)
    monkeypatch.setattr(node_module, "load_reference_video_frames", decode_video)

    class Tokenizer:
        def __call__(self, value, *, add_special_tokens):
            assert add_special_tokens is False
            if value == prompt:
                events.append("tokenize prompt")
            return {
                "input_ids": {
                    "a fox": [10, 11],
                    "<Picture 1>: ": [20],
                    "<Audio 1>: ": [21],
                    "<Video 1>: ": [22],
                    "<0.2 seconds>": [23],
                    "<1.0 seconds>": [24],
                    "<Audio 2>: ": [25],
                }[value]
            }

        def convert_tokens_to_ids(self, token):
            return {"<|vision_start|>": 30, "<|image_pad|>": 31, "<|vision_end|>": 32, "<|video_pad|>": 33}[token]

    def process_images(*, images, return_tensors):
        assert len(images) == 1 and images[0].mode == "RGB"
        assert return_tensors == "pt"
        events.append("process images")
        return {"pixel_values": torch.zeros(8, 3), "image_grid_thw": torch.tensor([[1, 2, 4]])}

    def process_videos(*, videos, do_sample_frames, return_tensors):
        assert len(videos) == 1 and videos[0].shape == (3, 2, 2, 3)
        assert do_sample_frames is False and return_tensors == "pt"
        events.append("process videos")
        return {"pixel_values_videos": torch.zeros(16, 3), "video_grid_thw": torch.tensor([[2, 2, 4]])}

    process_images.merge_size = 2
    process_videos.temporal_patch_size = 2
    processor = SimpleNamespace(image_processor=process_images, video_processor=process_videos)
    encoder = Int8ConvrotLinear(torch.zeros((3, 4), dtype=torch.int8), torch.ones(3), convrot=False)
    encoder.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=64))
    models = {
        SubModelType.TextEncoder: encoder,
        SubModelType.Tokenizer: Tokenizer(),
        SubModelType.Processor: processor,
    }

    def part(submodel):
        return ModelIdentifierField(
            key="enc",
            hash="h",
            name="enc",
            base=BaseModelType.MiniMaxH3,
            type=ModelType.Qwen3VLEncoder,
            submodel_type=submodel,
        )

    class Loaded:
        compute_device = torch.device("cpu")

        def __init__(self, submodel):
            self.submodel = submodel

        @property
        def model(self):
            return models[self.submodel]

        @contextmanager
        def model_on_device(self, **kwargs):
            if self.submodel == SubModelType.TextEncoder:
                events.append(("lock text_encoder", kwargs))
            try:
                yield None, models[self.submodel]
            finally:
                if self.submodel == SubModelType.TextEncoder:
                    events.append("unlock text_encoder")

    def load(identifier):
        events.append(f"load {identifier.submodel_type.value}")
        return Loaded(identifier.submodel_type)

    def run(model, actual_processor, token_ids, vision_inputs, device):
        assert model is encoder and actual_processor is processor
        assert device.type == "cpu"
        assert token_ids == expected_ids
        assert set(vision_inputs or {}) == {
            key
            for event, keys in (
                ("process images", ("pixel_values", "image_grid_thw")),
                ("process videos", ("pixel_values_videos", "video_grid_thw")),
            )
            if event in expected_vision_events
            for key in keys
        }
        events.append("forward")
        return torch.tensor(token_ids, dtype=torch.float32).view(1, -1, 1)

    def save(data):
        events.append("save")
        saved.append(data.conditionings[0])
        return "cond"

    monkeypatch.setattr(text_conditioning, "run_text_conditioner", run)
    node = node_module.MiniMaxH3TextEncoderInvocation(
        id="prompt",
        prompt=prompt,
        text_encoder=MiniMaxH3TextEncoderField(
            text_encoder=part(SubModelType.TextEncoder),
            tokenizer=part(SubModelType.Tokenizer),
            processor=part(SubModelType.Processor),
        ),
        width=32,
        height=32,
        **options,
    )
    output = node.invoke(
        SimpleNamespace(
            images=SimpleNamespace(get_pil=read_image),
            models=SimpleNamespace(load=load),
            util=SimpleNamespace(signal_progress=lambda _message: None),
            conditioning=SimpleNamespace(save=save),
        )
    )

    # The 3x4 int8 Linear estimates two weight-sized bf16 tensors (48 bytes).
    expected_bytes = text_conditioning.estimate_conditioner_working_memory(len(expected_ids), patches) + 48
    assert [event for event in events if isinstance(event, tuple) and event[0] == "lock text_encoder"] == [
        ("lock text_encoder", {"working_mem_bytes": expected_bytes})
    ]
    encoder_load = events.index("load text_encoder")
    assert encoder_load < events.index("load tokenizer")
    assert encoder_load < events.index("load processor")

    admission = events.index(("lock text_encoder", {"working_mem_bytes": expected_bytes}))
    for event in (*expected_media_events, *expected_vision_events, "tokenize prompt"):
        assert events.index(event) < admission, event
    assert admission < events.index("forward") < events.index("unlock text_encoder") < events.index("save")
    assert output.conditioning.conditioning_name == "cond"
    (conditioning,) = saved
    assert conditioning.prompt_embeds.device.type == conditioning.text_token_tags.device.type == "cpu"
    assert conditioning.prompt_embeds.flatten().tolist() == expected_ids
    expected_tags = [MINIMAX_H3_TEXT_TAG] * len(expected_ids)
    for position in vision_positions:
        expected_tags[position] = MINIMAX_H3_VIDEO_TAG
    assert conditioning.text_token_tags.tolist() == expected_tags
    assert conditioning.keyframe_anchors == (("last",) if mode == "last-keyframe" else ())
    assert conditioning.width == conditioning.height == (32 if mode == "last-keyframe" else None)
    assert conditioning.reference_num_frames == (25 if mode == "ref2va" else None)
    assert conditioning.reference_signature == (
        ("video:clip:va:0--1:25", "image:frame:match:32x32", "audio:sound:a:0--1:25") if mode == "ref2va" else ()
    )
