"""A canceled PiD node stops at its next stage boundary or sampler step, unlocks what it holds, and saves no image."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image
from transformers import BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase

from invokeai.app.invocations.pid import (
    flux2_pid_decode,
    flux_pid_decode,
    pid_upscale,
    qwen_image_pid_decode,
    sd3_pid_decode,
    sdxl_pid_decode,
    z_image_pid_decode,
)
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


PID_NODES = [
    (flux_pid_decode, flux_pid_decode.FluxPiDDecodeInvocation, BaseModelType.Flux),
    (flux2_pid_decode, flux2_pid_decode.Flux2PiDDecodeInvocation, BaseModelType.Flux2),
    (qwen_image_pid_decode, qwen_image_pid_decode.QwenImagePiDDecodeInvocation, BaseModelType.QwenImage),
    (sd3_pid_decode, sd3_pid_decode.SD3PiDDecodeInvocation, BaseModelType.StableDiffusion3),
    (sdxl_pid_decode, sdxl_pid_decode.SDXLPiDDecodeInvocation, BaseModelType.StableDiffusionXL),
    (z_image_pid_decode, z_image_pid_decode.ZImagePiDDecodeInvocation, BaseModelType.Flux),
    (pid_upscale, PiDUpscaleInvocation, BaseModelType.Flux),
]


@pytest.mark.parametrize("canceled_during", ["decode-return", "image-conversion"])
@pytest.mark.parametrize(("module", "node", "base"), PID_NODES, ids=[node.get_type() for _, node, _ in PID_NODES])
def test_pid_node_canceled_after_its_last_sampler_poll_saves_no_image(
    monkeypatch: pytest.MonkeyPatch, flux_shaped_vae, module, node, base: BaseModelType, canceled_during: str
) -> None:
    """The sampler has returned, so only the node itself can still keep the image out of the gallery."""
    canceled = False

    def cancel_at(moment: str) -> None:
        nonlocal canceled
        canceled = canceled or moment == canceled_during

    class FinishedDecoder:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def decode(self, **kwargs: object) -> torch.Tensor:
            cancel_at("decode-return")
            return torch.zeros(1, 3, 8, 8)

    fromarray = Image.fromarray

    def convert(*args: object, **kwargs: object) -> Image.Image:
        cancel_at("image-conversion")
        return fromarray(*args, **kwargs)

    # The model work ahead of and including the sampler is not under test.
    monkeypatch.setattr(module, "PiDDecoder", FinishedDecoder)
    monkeypatch.setattr(module, "encode_pid_caption", lambda *args: (torch.zeros(1, 4, 6), torch.ones(1, 4)))
    monkeypatch.setattr(module, "estimate_pid_decode_working_memory", lambda *args, **kwargs: 0)
    if module is flux2_pid_decode:
        monkeypatch.setattr(module, "load_vae_bn_stats", lambda *args: (torch.zeros(1), torch.ones(1)))
        monkeypatch.setattr(module, "pack_flux2_latent_for_pid", lambda latents, *stats: latents)
    if module is pid_upscale:
        monkeypatch.setattr(module.FluxVaeEncodeInvocation, "vae_encode", lambda **kwargs: torch.zeros(1, 16, 8, 8))
    monkeypatch.setattr(Image, "fromarray", convert)

    handles = {
        name: SimpleNamespace(
            compute_device=torch.device("cpu"),
            model=model,
            model_on_device=lambda model=model, **kwargs: nullcontext((None, model)),
        )
        for name, model in (("decoder", tiny_pid_net()), ("vae", flux_shaped_vae()))
    }
    context = MagicMock()
    context.models.load.side_effect = handles.__getitem__
    context.models.get_config.return_value = SimpleNamespace(base=base)
    context.tensors.load.return_value = torch.zeros(1, 16, 8, 8)
    context.images.get_pil.return_value = Image.new("RGB", (64, 64))
    context.util.is_canceled.side_effect = lambda: canceled
    invocation = node.model_construct(
        prompt="a moon",
        image=SimpleNamespace(image_name="source"),
        latents=SimpleNamespace(latents_name="latents"),
        vae=SimpleNamespace(vae="vae"),
        gemma2_encoder=SimpleNamespace(text_encoder="encoder", tokenizer="tokenizer"),
        pid_decoder=SimpleNamespace(decoder="decoder"),
    )

    with pytest.raises(CanceledException):
        invocation.invoke(context)

    context.images.save.assert_not_called()
