"""Tiny real Spandrel upscalers, for tests that identify or re-identify one from disk."""

from pathlib import Path

import torch
from safetensors.torch import save_file
from spandrel.architectures.Compact import Compact
from spandrel.architectures.DAT import DAT
from spandrel.architectures.ESRGAN import ESRGAN
from spandrel.architectures.SwinIR import SwinIR


def write_compact_upscaler(path: Path, scale: int, key_prefix: str = "") -> Path:
    """Save a minimal Compact (Real-ESRGAN SRVGG) model with the given native scale to `path`.

    The suffix of `path` picks the format: `.pth` is pickled, anything else is safetensors.
    """
    model = Compact(num_in_ch=3, num_out_ch=3, num_feat=8, num_conv=2, upscale=scale)
    state_dict = {f"{key_prefix}{key}": tensor for key, tensor in model.state_dict().items()}
    if path.suffix == ".pth":
        torch.save(state_dict, path)
    else:
        save_file(state_dict, path)
    return path


def write_swinir_upscaler(path: Path) -> Path:
    """Save a minimal 2x SwinIR model to `path`."""
    model = SwinIR(
        img_size=16,
        embed_dim=12,
        depths=[1],
        num_heads=[2],
        window_size=8,
        mlp_ratio=2.0,
        upscale=2,
        upsampler="pixelshuffledirect",
    )
    save_file(model.state_dict(), path)
    return path


def write_dat_upscaler(path: Path) -> Path:
    """Save a minimal 3x DAT model to `path`."""
    model = DAT(
        img_size=16,
        embed_dim=32,
        split_size=[2, 4],
        depth=[2],
        num_heads=[2],
        expansion_factor=2.0,
        upscale=3,
        upsampler="pixelshuffledirect",
    )
    save_file(model.state_dict(), path)
    return path


def write_esrgan_upscaler(path: Path) -> Path:
    """Save a minimal 4x ESRGAN model to `path`."""
    model = ESRGAN(num_filters=8, num_blocks=1, scale=4)
    save_file(model.state_dict(), path)
    return path
