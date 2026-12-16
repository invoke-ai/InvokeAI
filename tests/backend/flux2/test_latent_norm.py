from contextlib import contextmanager

import torch

from invokeai.backend.flux2.latent_norm import load_vae_bn_stats


class _LoadedVae:
    def __init__(self, vae: torch.nn.Module) -> None:
        self.vae = vae
        self.compute_device = torch.device("meta")

    @contextmanager
    def model_in_ram(self):
        yield self.vae


def test_load_stats_copies_to_compute_device_without_moving_vae() -> None:
    vae = torch.nn.Module()
    vae.bn = torch.nn.BatchNorm2d(128, affine=False)
    original_mean = vae.bn.running_mean.clone()
    original_var = vae.bn.running_var.clone()

    stats = load_vae_bn_stats(_LoadedVae(vae))

    assert stats is not None
    mean, std = stats
    assert mean.device.type == "meta"
    assert std.device.type == "meta"
    assert vae.bn.running_mean.device.type == "cpu"
    assert vae.bn.running_var.device.type == "cpu"
    torch.testing.assert_close(vae.bn.running_mean, original_mean)
    torch.testing.assert_close(vae.bn.running_var, original_var)
