from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningMode
from invokeai.backend.stable_diffusion.diffusion.regional_ip_data import RegionalIPData
from invokeai.backend.stable_diffusion.extensions.ip_adapter import IPAdapterAttentionWeights, IPAdapterExt


@pytest.mark.parametrize(
    ("conditioning_mode", "expected"),
    [
        (ConditioningMode.Negative, torch.tensor([[[0.5, 1.5]]])),
        (ConditioningMode.Positive, torch.zeros((1, 1, 2))),
    ],
)
def test_style_precise_sequential_guidance_preserves_all_images(conditioning_mode, expected):
    # Two reference images have distinct projected embeddings. The negative branch should attend to both; the
    # positive branch should receive zero image embeddings for style_precise.
    uncond = torch.zeros((2, 1, 2))
    cond = torch.tensor([[[1.0, 0.0]], [[0.0, 3.0]]])
    ip_data = RegionalIPData(
        image_prompt_embeds=[torch.stack([uncond, cond])],
        scales=[1.0],
        masks=[torch.ones((1, 1, 1, 1))],
        dtype=torch.float32,
        device=torch.device("cpu"),
        cond_mode=conditioning_mode,
        max_downscale_factor=1,
    )

    attention_processor = SimpleNamespace(
        _ip_adapter_attention_weights=[
            IPAdapterAttentionWeights(
                ip_adapter_weights=SimpleNamespace(to_k_ip=torch.nn.Identity(), to_v_ip=torch.nn.Identity()),
                skip=False,
                negative=True,
            )
        ]
    )
    query = torch.zeros((1, 1, 1, 2))
    hidden_states = torch.zeros((1, 1, 2))
    encoder_hidden_states = torch.zeros((1, 1, 2))

    output = IPAdapterExt.run_adapters(
        attention_processor,
        SimpleNamespace(heads=1),
        query,
        hidden_states,
        encoder_hidden_states,
        ip_data,
    )

    torch.testing.assert_close(output, expected)
