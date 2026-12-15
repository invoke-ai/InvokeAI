"""Model-cache lifecycle for SenseNova self-correction."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.invocations.sensenova import self_correction
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel


@pytest.mark.parametrize("fail_phase", [None, "prefill", "decode", "denoise", "vision", "feedback"])
@pytest.mark.parametrize("cpu_vision", [False, True])
def test_cache_backed_self_correction(monkeypatch, tmp_path, fail_phase, cpu_vision):
    events = []
    active = set()

    device = torch.device("cuda:1")
    vision_device = torch.device("cpu") if cpu_vision else device

    main = MagicMock(spec=NEOChatModel)
    main.patch_size = 16
    main.downsample_ratio = 0.5

    generation = MagicMock(spec=NEOChatModel)
    head = torch.nn.Linear(4, 8)
    tower = MagicMock(spec=NEOVisionModel)
    tokenizer = object()

    class Handle:
        def __init__(self, name, model, compute_device):
            self.name = name
            self.model = model
            self.compute_device = compute_device

        @contextmanager
        def scope(self, reservation):
            assert self.name not in active
            active.add(self.name)
            events.append(("lock", self.name, reservation))

            try:
                yield self.model
            finally:
                active.remove(self.name)
                events.append(("unlock", self.name))

        @contextmanager
        def model_in_ram(self):
            with self.scope(None) as model:
                yield model

        @contextmanager
        def model_on_device(self, *, working_mem_bytes):
            with self.scope(working_mem_bytes) as model:
                yield None, model

    handles = {
        SubModelType.SenseNovaUnderstanding: Handle("understanding", main, device),
        SubModelType.SenseNovaGeneration: Handle("generation", generation, device),
        SubModelType.Tokenizer: Handle("tokenizer", tokenizer, torch.device("cpu")),
        SubModelType.LanguageModelHead: Handle("head", head, device),
        SubModelType.VisionEncoder: Handle("vision", tower, vision_device),
    }

    def load(identifier, submodel_type=None):
        return handles[submodel_type]

    context = SimpleNamespace(
        models=SimpleNamespace(
            load=load,
            get_config=lambda identifier: object(),
            get_absolute_path=lambda config: tmp_path,
        ),
    )

    monkeypatch.setattr(
        self_correction,
        "get_sensenova_language_head_size",
        lambda path: 1000,
    )

    monkeypatch.setattr(
        self_correction,
        "validate_vision_image_size",
        lambda *args: None,
    )

    monkeypatch.setattr(
        self_correction,
        "tokenize_interleaved_prefixes",
        lambda *args, **kwargs: (
            torch.zeros((1, 512), dtype=torch.long),
            torch.zeros((1, 32), dtype=torch.long),
        ),
    )

    def estimate(model, **kwargs):
        assert kwargs["positive_tokens"] == 512
        assert kwargs["image_conditioned_tokens"] == 32
        assert kwargs["device"] == device
        assert active == {"tokenizer", "understanding"}

        return SimpleNamespace(
            combined_bytes=10000,
            prefill_bytes=4000,
            decode_bytes=5000,
            denoise_bytes=9000,
            feedback_bytes=7000,
        )

    monkeypatch.setattr(
        self_correction,
        "estimate_interleaved_memory_plan",
        estimate,
    )

    def generate(model, language_context, vision_context, tokenizer, prompt, **kwargs):
        assert model is None
        expert_context = kwargs["expert_context"]
        assert active == {"tokenizer"}

        def maybe_fail(phase):
            if fail_phase == phase:
                raise RuntimeError("Inference failed")

        for phase, live_bytes in (("prefill", 0), ("decode", 1000)):
            with expert_context(phase, live_bytes) as expert:
                assert expert is main
                assert active == {"understanding", "tokenizer"}
                with language_context(live_bytes) as loaded_head:
                    assert loaded_head is head
                    assert active == {"understanding", "tokenizer", "head"}
                    maybe_fail(phase)
            assert active == {"tokenizer"}

        with expert_context("denoise", 2000) as expert:
            assert expert is generation
            assert active == {"generation", "tokenizer"}
            maybe_fail("denoise")

        with vision_context(3000) as (loaded_tower, actual_device):
            assert loaded_tower is tower
            assert actual_device == vision_device
            assert active == {"tokenizer", "vision"}
            maybe_fail("vision")

        with expert_context("feedback", 3000) as expert:
            assert expert is main
            with language_context(3000) as loaded_head:
                assert loaded_head is head
                maybe_fail("feedback")

        assert active == {"tokenizer"}
        return torch.zeros((1, 3, 64, 64))

    monkeypatch.setattr(
        self_correction,
        "generate_self_corrected_image",
        generate,
    )

    def run():
        return self_correction.run_self_correction(
            context,
            object(),
            "A flower.",
            width=64,
            height=64,
            steps=2,
            cfg_scale=4.0,
            seed=42,
        )

    if fail_phase is not None:
        with pytest.raises(RuntimeError, match="Inference failed"):
            run()
    else:
        result = run()
        assert result.shape == (1, 3, 64, 64)
        assert result.device.type == "cpu"

    assert not active

    if fail_phase is None:
        assert events == [
            ("lock", "tokenizer", None),
            ("lock", "understanding", None),
            ("unlock", "understanding"),
            ("lock", "understanding", 5000),
            ("lock", "head", 4000),
            ("unlock", "head"),
            ("unlock", "understanding"),
            ("lock", "understanding", 5000),
            ("lock", "head", 4000),
            ("unlock", "head"),
            ("unlock", "understanding"),
            ("lock", "generation", 7000),
            ("unlock", "generation"),
            ("lock", "vision", 7000 if cpu_vision else 4000),
            ("unlock", "vision"),
            ("lock", "understanding", 5000),
            ("lock", "head", 4000),
            ("unlock", "head"),
            ("unlock", "understanding"),
            ("unlock", "tokenizer"),
        ]
