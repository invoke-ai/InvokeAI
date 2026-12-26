"""The shared PiD caption stage must release Gemma before the decoder competes for memory."""

import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image
from transformers import BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase

from invokeai.app.invocations.pid import sd3_pid_decode
from invokeai.app.invocations.pid.flux2_pid_decode import Flux2PiDDecodeInvocation
from invokeai.app.invocations.pid.pid_upscale import PiDUpscaleInvocation
from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.pid.decode import PID_MODEL_MAX_LENGTH
from invokeai.backend.util.devices import TorchDevice


@pytest.mark.parametrize("encoder_fails", [False, True])
def test_pid_releases_only_the_finished_caption_encoder_before_decode(
    uncached_model_context, monkeypatch: pytest.MonkeyPatch, encoder_fails: bool
) -> None:
    context = uncached_model_context
    events = []
    handles = []
    encoder = MagicMock(spec=PreTrainedModel)
    tokenizer = MagicMock(spec=PreTrainedTokenizerBase)
    tokenizer.padding_side = "left"
    tokenizer.encode.return_value = [1, 2]
    tokens = torch.ones(1, PID_MODEL_MAX_LENGTH, dtype=torch.long)
    tokenizer.return_value = BatchEncoding({"input_ids": tokens, "attention_mask": tokens})
    encoder.return_value = (tokens.unsqueeze(-1).float(),)
    if encoder_fails:
        encoder.side_effect = RuntimeError("caption failed")
    models = {"encoder": encoder, "tokenizer": tokenizer, "decoder": torch.nn.Linear(1, 1, dtype=torch.float64)}

    class Handle:
        compute_device = torch.device("cpu")

        def __init__(self, key):
            self.key = key
            self.model = models[key]

        @contextmanager
        def model_on_device(self, **kwargs):
            try:
                yield None, self.model
            finally:
                events.append(f"unlock:{self.key}")

    def load(key):
        if key == "decoder":
            events.append("load:decoder")
            assert all(ref() is None for ref in handles), "caption handles still protect the cache entries"
        handle = Handle(key)
        handles.append(weakref.ref(handle))
        return handle

    def offload(key):
        events.append(f"offload:{key}")
        return 0  # No resident weights to move. Caption temporaries can still need reclaiming.

    def decode(self, *, latent, caption_embs, caption_mask, **kwargs):
        assert latent.device == caption_embs.device == torch.device("cpu")
        assert latent.dtype == caption_embs.dtype == torch.float64
        torch.testing.assert_close(caption_embs.float(), tokens.unsqueeze(-1).float())
        torch.testing.assert_close(caption_mask, tokens.bool())
        return torch.zeros(1, 3, 4, 4)

    # A session can select a different device from the model handle.
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("meta"))
    monkeypatch.setattr(sd3_pid_decode, "PidNet", torch.nn.Linear)
    monkeypatch.setattr(sd3_pid_decode.PiDDecoder, "decode", decode)
    monkeypatch.setattr(context.cache.memory_manager, "offload_model_from_vram", offload)
    monkeypatch.setattr(
        MemoryManager,
        "reclaim_unused_memory",
        staticmethod(lambda *, collect_cycles=True: events.append(("reclaim", collect_cycles))),
    )
    context.models.load.side_effect = load
    context.models.get_config.return_value = SimpleNamespace(base=BaseModelType.StableDiffusion3)
    context.tensors.load.return_value = torch.zeros(1, 16, 4, 4)
    context.config.get.return_value.pid_memory_optimization = True
    context.images.save.return_value = SimpleNamespace(image_name="decoded", width=4, height=4)
    context.images.precise_storage_enabled = False
    invocation = sd3_pid_decode.SD3PiDDecodeInvocation.model_construct(
        prompt="a moon",
        latents=SimpleNamespace(latents_name="latents"),
        gemma2_encoder=SimpleNamespace(text_encoder="encoder", tokenizer="tokenizer"),
        pid_decoder=SimpleNamespace(decoder="decoder"),
    )

    if encoder_fails:
        with pytest.raises(RuntimeError, match="caption failed"):
            invocation.invoke(context)
        assert events == ["unlock:tokenizer", "unlock:encoder"]
    else:
        invocation.invoke(context)
        assert events == [
            "unlock:tokenizer",
            "unlock:encoder",
            "offload:encoder",
            ("reclaim", False),
            "load:decoder",
            "unlock:decoder",
            ("reclaim", False),
        ]
    assert tokenizer.padding_side == "left"


@pytest.mark.parametrize("upscale", [False, True], ids=["flux2-statistics", "upscale-encode"])
def test_pid_drops_the_previous_vae_before_loading_gemma(flux_shaped_vae, upscale: bool) -> None:
    context = MagicMock()
    context.models.get_config.return_value.base = BaseModelType.Flux if upscale else BaseModelType.Flux2
    context.images.has_precise_asset.return_value = False
    context.images.get_pil.return_value = Image.new("RGB", (64, 64))
    context.tensors.load.return_value = torch.zeros(1, 32, 4, 4)
    references = []

    class CaptionStarted(Exception):
        pass

    class VaeHandle:
        compute_device = torch.device("cpu")

        def model_on_device(self, **kwargs):
            return nullcontext((None, self.model))

        def model_in_ram(self):
            return nullcontext(self.model)

    def load(key):
        if key == "encoder":
            assert references and all(ref() is None for ref in references)
            raise CaptionStarted
        assert key == "vae"
        handle = VaeHandle()
        if upscale:
            handle.model = flux_shaped_vae()
        else:
            handle.model = torch.nn.Module()
            handle.model.bn = torch.nn.BatchNorm2d(128)
        references.extend((weakref.ref(handle), weakref.ref(handle.model)))
        return handle

    context.models.load.side_effect = load
    cls = PiDUpscaleInvocation if upscale else Flux2PiDDecodeInvocation
    invocation = cls.model_construct(
        prompt="a moon",
        image=SimpleNamespace(image_name="source"),
        latents=SimpleNamespace(latents_name="latents"),
        vae=SimpleNamespace(vae="vae"),
        gemma2_encoder=SimpleNamespace(text_encoder="encoder", tokenizer="tokenizer"),
        pid_decoder=SimpleNamespace(decoder="decoder"),
    )
    with pytest.raises(CaptionStarted):
        invocation.invoke(context)
