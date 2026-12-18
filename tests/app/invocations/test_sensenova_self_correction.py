"""Model-cache lifecycle for SenseNova self-correction."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.invocations.sensenova import self_correction
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel


@pytest.mark.parametrize(
    "fail_phase",
    [
        None,
        "prefill",
        "decode",
        "denoise",
        "denoise-cancel",
        "revision-cancel",
        "vision",
        "feedback",
        "head-admission",
        "prefill-oom",
        "feedback-oom",
        "expert-admission",
        "head-cancel",
        "expert-cancel",
    ],
)
@pytest.mark.parametrize("cpu_vision", [False, True])
@pytest.mark.parametrize("use_lora", [False, True])
def test_cache_backed_self_correction(monkeypatch, fail_phase, cpu_vision, use_lora):
    events = []
    active = set()
    patch_events = []
    patch_active = False

    adapter_identifier = object()
    adapter_handle = object()
    generation_cached_weights = {}
    loras = [SimpleNamespace(lora=adapter_identifier, weight=1.0)] if use_lora else None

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
            assert not patch_active
            assert self.name not in active
            active.add(self.name)
            events.append(("lock", self.name, reservation))

            try:
                yield self.model
            finally:
                assert not patch_active
                active.remove(self.name)
                events.append(("unlock", self.name))

        @contextmanager
        def model_in_ram(self):
            with self.scope(None) as model:
                yield model

        @contextmanager
        def model_on_device(self, *, working_mem_bytes):
            with self.scope(working_mem_bytes) as model:
                if fail_phase == "head-admission" and self.name == "head":
                    assert active == {"tokenizer", "head"}
                    raise RuntimeError("Inference failed")
                if fail_phase == "expert-admission" and self.name == "understanding":
                    assert active == {"tokenizer", "head", "understanding"}
                    raise RuntimeError("Inference failed")
                yield generation_cached_weights if self.name == "generation" else None, model

    handles = {
        SubModelType.SenseNovaUnderstanding: Handle("understanding", main, device),
        SubModelType.SenseNovaGeneration: Handle("generation", generation, device),
        SubModelType.Tokenizer: Handle("tokenizer", tokenizer, torch.device("cpu")),
        SubModelType.LanguageModelHead: Handle("head", head, device),
        SubModelType.VisionEncoder: Handle("vision", tower, vision_device),
    }

    def load(identifier, submodel_type=None):
        if identifier is adapter_identifier:
            assert use_lora
            assert submodel_type is None
            assert active == {"tokenizer", "generation"}
            return adapter_handle
        return handles[submodel_type]

    @contextmanager
    def patch_scope(expert, adapters, *, device, cached_weights, check_cancel):
        nonlocal patch_active

        assert use_lora
        assert expert is generation
        assert active == {"tokenizer", "generation"}
        assert device == handles[SubModelType.SenseNovaGeneration].compute_device
        assert cached_weights is generation_cached_weights
        assert list(adapters) == [(adapter_handle, 1.0)]
        assert not patch_active

        check_cancel()
        patch_active = True
        patch_events.append("apply")

        try:
            yield
        finally:
            assert active == {"tokenizer", "generation"}
            patch_active = False
            patch_events.append("restore")

    monkeypatch.setattr(
        self_correction,
        "apply_sensenova_loras",
        patch_scope,
    )

    context = SimpleNamespace(
        models=SimpleNamespace(
            load=load,
        ),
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

    def denoise_workspace(positive_length, image_length):
        assert (positive_length, image_length) == (513, 33)
        return 6000

    def feedback_workspace(positive_length, image_length):
        assert (positive_length, image_length) == (513, 33)
        return 6500

    def decode_workspace(positive_length, image_length, remaining_text_tokens):
        assert (positive_length, image_length, remaining_text_tokens) == (512, 32, 2048)
        return 4500

    def estimate(model, **kwargs):
        assert kwargs["positive_tokens"] == 512
        assert kwargs["image_conditioned_tokens"] == 32
        assert kwargs["device"] == device
        assert active == {"tokenizer", "understanding"}

        return SimpleNamespace(
            combined_bytes=10000,
            prefill_bytes=4000,
            decode_bytes=5000,
            decode_bytes_for_prefixes=decode_workspace,
            denoise_bytes=9000,
            denoise_bytes_for_prefixes=denoise_workspace,
            feedback_bytes=7000,
            feedback_bytes_for_prefixes=feedback_workspace,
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
            if fail_phase == f"{phase}-oom":
                raise torch.OutOfMemoryError("Attention allocation refused")
            if fail_phase == phase:
                raise RuntimeError("Inference failed")

        for phase, live_bytes in (("prefill", 0), ("decode", 1000)):
            with expert_context(
                phase, live_bytes, 512 if live_bytes else 0, 32 if live_bytes else 0, 2048 if phase == "decode" else 0
            ) as expert:
                assert expert is main
                assert active == {"understanding", "tokenizer", "head"}
                with language_context(live_bytes) as loaded_head:
                    assert loaded_head is head
                    assert active == {"understanding", "tokenizer", "head"}
                    maybe_fail(phase)
                # A second projection access must reuse the same pinned head.
                with language_context(live_bytes) as loaded_head:
                    assert loaded_head is head
                assert active == {"understanding", "tokenizer", "head"}
            assert active == {"tokenizer"}

        with expert_context("denoise", 2000, 513, 33, 0) as expert:
            assert expert is generation
            assert active == {"generation", "tokenizer"}
            assert patch_active is use_lora
            with pytest.raises(RuntimeError, match="requires an understanding phase"):
                with language_context(2000):
                    pytest.fail("Head must not be available during denoising")
            maybe_fail("denoise")
            if fail_phase == "denoise-cancel":
                raise CanceledException

        assert not patch_active

        with vision_context(3000, 513, 33) as (loaded_tower, actual_device):
            assert loaded_tower is tower
            assert actual_device == vision_device
            assert active == {"tokenizer", "vision"}
            maybe_fail("vision")

        with expert_context("feedback", 3000, 513, 33, 0) as expert:
            assert expert is main
            assert active == {"understanding", "tokenizer", "head"}
            with language_context(3000) as loaded_head:
                assert loaded_head is head
                maybe_fail("feedback")

        assert active == {"tokenizer"}
        assert not patch_active

        # A revision must acquire a fresh generation scope and reapply its LoRA.
        with expert_context("denoise", 2000, 513, 33, 0) as expert:
            assert expert is generation
            assert active == {"generation", "tokenizer"}
            assert patch_active is use_lora

            if fail_phase == "revision-cancel":
                raise CanceledException

        assert not patch_active
        assert active == {"tokenizer"}
        return torch.zeros((1, 3, 64, 64))

    monkeypatch.setattr(
        self_correction,
        "generate_self_corrected_image",
        generate,
    )

    def check_cancel():
        if fail_phase == "head-cancel" and active == {"tokenizer", "head"}:
            raise CanceledException
        if fail_phase == "expert-cancel" and active == {"tokenizer", "head", "understanding"}:
            raise CanceledException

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
            loras=loras,
            check_cancel=check_cancel,
        )

    if fail_phase in ("head-cancel", "expert-cancel", "denoise-cancel", "revision-cancel"):
        with pytest.raises(CanceledException):
            run()
    elif fail_phase in ("prefill-oom", "feedback-oom"):
        with pytest.raises(torch.OutOfMemoryError, match="Attention allocation refused"):
            run()
    elif fail_phase is not None:
        with pytest.raises(RuntimeError, match="Inference failed"):
            run()
    else:
        result = run()
        assert result.shape == (1, 3, 64, 64)
        assert result.device.type == "cpu"

    assert not active
    assert not patch_active

    if use_lora:
        generation_admissions = sum(event[:2] == ("lock", "generation") for event in events)
        assert patch_events == ["apply", "restore"] * generation_admissions
    else:
        assert patch_events == []

    if fail_phase is None:
        assert events == [
            ("lock", "tokenizer", None),
            ("lock", "understanding", None),
            ("unlock", "understanding"),
            ("lock", "head", 4000),
            ("lock", "understanding", 4000),
            ("unlock", "understanding"),
            ("unlock", "head"),
            ("lock", "head", 3500),
            ("lock", "understanding", 3500),
            ("unlock", "understanding"),
            ("unlock", "head"),
            ("lock", "generation", 4000),
            ("unlock", "generation"),
            ("lock", "vision", 6500 if cpu_vision else 3500),
            ("unlock", "vision"),
            ("lock", "head", 3500),
            ("lock", "understanding", 3500),
            ("unlock", "understanding"),
            ("unlock", "head"),
            ("lock", "generation", 4000),
            ("unlock", "generation"),
            ("unlock", "tokenizer"),
        ]
