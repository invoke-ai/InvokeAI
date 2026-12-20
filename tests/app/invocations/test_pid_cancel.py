"""A canceled PiD node stops at its next stage boundary or sampler step, unlocks what it holds, and saves no image."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image
from transformers import BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase

from invokeai.app.invocations.pid.pid_upscale import PiDUpscaleInvocation
from invokeai.app.invocations.pid.sd3_pid_decode import SD3PiDDecodeInvocation
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.pid.decode import PID_MODEL_MAX_LENGTH
from tests.fixtures.tiny_pid_net import TINY_PID_CAPTION_WIDTH, TINY_PID_LATENT_CHANNELS, tiny_pid_net


@pytest.mark.parametrize("canceled_after_steps", [0, 1], ids=["during-caption", "during-first-step"])
def test_canceled_pid_decode_unlocks_its_models_and_saves_no_image(
    uncached_model_context, canceled_after_steps: int
) -> None:
    context = uncached_model_context
    net = tiny_pid_net()
    forwards = 0

    def count_forward(*_: object) -> None:
        nonlocal forwards
        forwards += 1

    net.register_forward_hook(count_forward)

    tokens = torch.ones(1, PID_MODEL_MAX_LENGTH, dtype=torch.long)
    encoder = MagicMock(spec=PreTrainedModel)
    encoder.return_value = (torch.zeros(1, PID_MODEL_MAX_LENGTH, TINY_PID_CAPTION_WIDTH),)
    tokenizer = MagicMock(spec=PreTrainedTokenizerBase)
    tokenizer.encode.return_value = [1, 2]
    tokenizer.return_value = BatchEncoding({"input_ids": tokens, "attention_mask": tokens})
    models = {"encoder": encoder, "tokenizer": tokenizer, "decoder": net}
    locks: list[str] = []
    unlocks: list[str] = []

    class Handle:
        compute_device = torch.device("cpu")

        def __init__(self, key: str) -> None:
            self.key = key
            self.model = models[key]

        @contextmanager
        def model_on_device(self, **kwargs):
            locks.append(self.key)
            try:
                yield None, self.model
            finally:
                unlocks.append(self.key)

    context.models.load.side_effect = Handle
    context.models.get_config.return_value = SimpleNamespace(base=BaseModelType.StableDiffusion3)
    context.tensors.load.return_value = torch.randn(1, TINY_PID_LATENT_CHANNELS, 2, 2)
    context.config.get.return_value.pid_memory_optimization = False
    # The session's cancel flag, set while the caption encodes (0) or while the given step runs.
    context.util.is_canceled.side_effect = lambda: forwards >= canceled_after_steps
    invocation = SD3PiDDecodeInvocation.model_construct(
        prompt="a moon",
        latents=SimpleNamespace(latents_name="latents"),
        gemma2_encoder=SimpleNamespace(text_encoder="encoder", tokenizer="tokenizer"),
        pid_decoder=SimpleNamespace(decoder="decoder"),
    )

    with pytest.raises(CanceledException):
        invocation.invoke(context)

    assert forwards == canceled_after_steps
    loaded = [call.args[0] for call in context.models.load.call_args_list]
    assert ("decoder" in loaded) == (canceled_after_steps > 0)
    assert sorted(unlocks) == sorted(locks)
    context.images.save.assert_not_called()


def test_pid_upscale_canceled_during_the_vae_encode_does_not_load_gemma(flux_shaped_vae) -> None:
    class VaeHandle:
        compute_device = torch.device("cpu")
        model = flux_shaped_vae()

        def model_on_device(self, **kwargs):
            return nullcontext((None, self.model))

    context = MagicMock()
    context.models.get_config.return_value.base = BaseModelType.Flux
    context.images.get_pil.return_value = Image.new("RGB", (64, 64))
    context.models.load.return_value = VaeHandle()
    context.util.is_canceled.return_value = True
    invocation = PiDUpscaleInvocation.model_construct(
        prompt="a moon",
        image=SimpleNamespace(image_name="source"),
        vae=SimpleNamespace(vae="vae"),
        gemma2_encoder=SimpleNamespace(text_encoder="encoder", tokenizer="tokenizer"),
        pid_decoder=SimpleNamespace(decoder="decoder"),
    )

    with pytest.raises(CanceledException):
        invocation.invoke(context)

    assert [call.args[0] for call in context.models.load.call_args_list] == ["vae"]
    context.images.save.assert_not_called()
