from types import SimpleNamespace

import torch

from invokeai.backend.stable_diffusion.diffusers_pipeline import StableDiffusionGeneratorPipeline


def test_unet_inputs_are_positional_so_the_hidiffusion_pre_hook_sees_them() -> None:
    class UNet(torch.nn.Module):
        def forward(self, sample, timestep, encoder_hidden_states, **kwargs):
            return SimpleNamespace(sample=sample)

    unet = UNet()
    hook_args = []
    unet.register_forward_pre_hook(lambda _module, args: hook_args.append(args))
    latents, timestep, text_embeddings = torch.ones((1, 4, 8, 8)), torch.tensor(1), torch.ones((1, 2, 3))

    StableDiffusionGeneratorPipeline._unet_forward(SimpleNamespace(unet=unet), latents, timestep, text_embeddings)

    (args,) = hook_args
    assert args[0] is latents
    assert args[1] is timestep
    assert args[2] is text_embeddings
