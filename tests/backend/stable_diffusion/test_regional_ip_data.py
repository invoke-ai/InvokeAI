import pytest
import torch

from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningMode
from invokeai.backend.stable_diffusion.diffusion.regional_ip_data import RegionalIPData


def test_regional_ip_data_supports_hidiffusion_raunet_downscale() -> None:
    regional_ip_data = RegionalIPData(
        image_prompt_embeds=[torch.zeros((1, 1, 4, 8))],
        scales=[1.0],
        masks=[torch.ones((1, 1, 192, 192))],
        dtype=torch.float32,
        device=torch.device("cpu"),
        cond_mode=ConditioningMode.Both,
    )

    masks = regional_ip_data.get_masks(query_seq_len=6 * 6)

    assert masks.shape == (1, 1, 6 * 6, 1)
    assert torch.count_nonzero(masks) == masks.numel()


def test_regional_ip_data_rejects_unprepared_hidiffusion_scale() -> None:
    regional_ip_data = RegionalIPData(
        image_prompt_embeds=[torch.zeros((1, 1, 4, 8))],
        scales=[1.0],
        masks=[torch.ones((1, 1, 192, 192))],
        dtype=torch.float32,
        device=torch.device("cpu"),
        cond_mode=ConditioningMode.Both,
        max_downscale_factor=16,
    )

    with pytest.raises(KeyError):
        regional_ip_data.get_masks(query_seq_len=6 * 6)


def test_each_ip_adapter_keeps_its_own_mask() -> None:
    regional_ip_data = RegionalIPData(
        image_prompt_embeds=[torch.zeros((1, 1, 4, 8))] * 2,
        scales=[1.0, 1.0],
        masks=[torch.zeros((1, 1, 16, 16)), torch.ones((1, 1, 16, 16))],
        dtype=torch.float32,
        device=torch.device("cpu"),
        cond_mode=ConditioningMode.Both,
        max_downscale_factor=2,
    )

    for query_seq_len in (16 * 16, 8 * 8):
        first, second = regional_ip_data.get_masks(query_seq_len)[0]
        assert torch.equal(first, torch.zeros((query_seq_len, 1)))
        assert torch.equal(second, torch.ones((query_seq_len, 1)))
