import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.invocations.flux2.flux2_denoise import Flux2DenoiseInvocation
from invokeai.app.invocations.flux3.flux3_denoise import Flux3DenoiseInvocation
from invokeai.app.invocations.pid.flux2_pid_decode import Flux2PiDDecodeInvocation
from invokeai.backend.flux2.latent_norm import read_vae_bn_stats
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData, Flux3ConditioningInfo
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.loaded_model import recording_model


@pytest.mark.parametrize("node", ["flux2", "flux3", "pid"])
def test_reading_latent_statistics_does_not_request_vae_placement(node: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    context = MagicMock()
    vae = SimpleNamespace(vae="vae")
    requests: list[int | None] = []

    class NoStatsVAE(torch.nn.Module):
        @property
        def bn(self) -> None:
            assert handle._cache_record.is_locked
            return None

    # A missing BN is optional for FLUX.2. The other nodes must reject it before loading anything else.
    with recording_model(NoStatsVAE(), requests, floor_gb=0) as handle:
        context.models.load.return_value = handle
        if node == "flux2":
            assert Flux2DenoiseInvocation.model_construct(vae=vae)._get_bn_stats(context) is None
        elif node == "flux3":
            context.models.get_config.return_value = SimpleNamespace(base=BaseModelType.Flux3, type=ModelType.Main)
            invocation = Flux3DenoiseInvocation.model_construct(vae=vae, transformer=MagicMock(), cfg_scale=1.0)
            with pytest.raises(ValueError, match="latent statistics"):
                invocation._run_diffusion(context)
        else:
            context.models.get_config.return_value = SimpleNamespace(base=BaseModelType.Flux2)
            pid = Flux2PiDDecodeInvocation.model_construct(vae=vae, latents=MagicMock(), pid_decoder=MagicMock())
            with pytest.raises(ValueError, match="BatchNorm statistics"):
                pid.invoke(context)
    assert requests == []


def test_flux2_copies_statistics_in_their_original_precision_before_normalization() -> None:
    vae = torch.nn.Module()
    vae.bn = torch.nn.BatchNorm2d(128, affine=False, dtype=torch.float16, eps=1e-4)
    vae.bn.running_mean.copy_(torch.linspace(-1, 1, 128))
    vae.bn.running_var.copy_(torch.linspace(0.0001, 2, 128))
    expected_mean = vae.bn.running_mean.clone()
    expected_std = torch.sqrt(vae.bn.running_var + 1e-4)
    with recording_model(vae, [], floor_gb=0) as handle:
        context = MagicMock()
        context.models.load.return_value = handle
        mean, std = Flux2DenoiseInvocation.model_construct(vae=SimpleNamespace(vae="vae"))._get_bn_stats(context)
    vae.bn.running_mean.zero_()
    torch.testing.assert_close(mean, expected_mean, rtol=0, atol=0)
    torch.testing.assert_close(std, expected_std, rtol=0, atol=0)
    # A non-CPU destination without needing an accelerator on the test runner.
    moved = read_vae_bn_stats(vae, device=torch.device("meta"))
    assert moved is not None and all(t.is_meta for t in moved)


def test_flux3_drops_the_vae_before_loading_the_transformer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    context = MagicMock()
    context.models.get_config.return_value = SimpleNamespace(base=BaseModelType.Flux3, type=ModelType.Main)
    context.conditioning.load.return_value = ConditioningFieldData(
        conditionings=[Flux3ConditioningInfo(prompt_embeds=torch.zeros(1, 8, 8))]
    )
    references = []

    class TransformerRequested(Exception):
        pass

    class VaeHandle:
        compute_device = torch.device("cpu")

        def model_in_ram(self):
            return nullcontext(self.model)

    def load(key):
        if key == "transformer":
            assert references and all(ref() is None for ref in references)
            raise TransformerRequested
        handle = VaeHandle()
        handle.model = torch.nn.Module()
        handle.model.bn = torch.nn.BatchNorm2d(128, affine=False)
        references.extend((weakref.ref(handle), weakref.ref(handle.model)))
        return handle

    context.models.load.side_effect = load
    invocation = Flux3DenoiseInvocation.model_construct(
        vae=SimpleNamespace(vae="vae"),
        transformer=SimpleNamespace(transformer="transformer", loras=[]),
        positive_conditioning=SimpleNamespace(conditioning_name="positive"),
        width=32,
        height=32,
        steps=2,
    )
    with pytest.raises(TransformerRequested):
        invocation._run_diffusion(context)
