"""Which pass an SD1/SDXL, SD3, FLUX.1 or FLUX.2 VAE runs, and the pass over row strips that a GPU runs: the whole-image
result at a fraction of the memory.

A single pass on a CUDA or ROCm GPU runs over strips, whether no tile was asked for or one that covers the image; a pass
that splits into tiles, one on any other device, or any pass with the `vae_strips` setting off, is diffusers' own.
`decode_latents` and `encode_image` set the tiling state with `scoped_vae_tiling`; `decode` and `encode` run under the
state the caller set (the SD1/SDXL nodes). The working-memory estimates read the same `runs_in_strips`, so they price the
pass that runs.

A diffusers pass keeps whole-image activations of its widest layers, several GB at 2048 px. In strips the norms and
convolutions of the decoder and encoder run over rows, and each result is written into the tensor that holds the layer's
output. The attention in the mid block runs whole: it sits at an eighth of the resolution, where its activations are
small (its score matrix, where a build materializes one, is not).

The result is the whole pass's, not a tiled approximation:

- A group norm's statistics are taken over the whole image first, then applied to each strip.
- A 3x3 convolution reads one row of halo on each side of its strip. The image's own first and last row get the zero
  row the convolution's padding would add.
- The convolutions and the mid block are called as modules, so partial loading, fp8 casting and quantized weights, which
  hook into the module call, keep working. A group norm's two weights are read and moved to the activation's device.

Only the layers these VAEs are built of by default are handled: resnet blocks with SiLU, strided downsampling, nearest
upsampling, and a mid block that is called as it is, at block widths no larger than the stock (128, 256, 512, 512) and
a decoder that never widens toward the image: the working-memory estimate counts the stock widths' tensors
(`HELD_VALUES_PER_PIXEL`). A VAE whose config names other layers or widths runs diffusers' pass
(`layers_run_in_strips`), and so does one with seamless axes, whose convolutions wrap around the image instead of
padding it.
"""

import inspect
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from types import MappingProxyType
from typing import Any, Final, Literal

import torch
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.autoencoders.autoencoder_tiny import AutoencoderTiny
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from diffusers.models.resnet import ResnetBlock2D

from invokeai.app.services.config.config_default import get_config
from invokeai.backend.util.vae_tiling_scope import scoped_vae_tiling

StripsVae = AutoencoderKL | AutoencoderKLFlux2
"""The autoencoders that are built of the same blocks, which the strips run."""

STRIP_ELEMENTS = 2**23
"""The most elements the largest tensor of one strip holds (16 MiB in bf16): rows enough to keep the GPU busy. The
fastest of 2**21 to 2**24 on an RTX 4090 at every size measured (768 to 2048 px). On an RX 9060 XT 2**21 is up to 12 %
faster, but 2**22 gives a 512-channel layer 16 rows at 1024 and 2048 px, where MIOpen picks a kernel two to three times
slower than at the heights around it."""

HELD_VALUES_PER_PIXEL: Final[Mapping[Literal["decode", "encode"], int]] = MappingProxyType(
    {"decode": 256 + 128 + 3, "encode": 3 + 128 + 128}
)
"""What a pass at the stock block widths (128, 256, 512, 512) holds at its peak, in values per output pixel. A VAE runs
in strips only at widths that hold no more (`layers_run_in_strips`). A decode holds its two
buffers (`_decoder_buffers`) and the image, an encode the image, the first convolution's output and a resnet's
intermediate result. The strips in flight come on top, about 0.1 GiB in bf16 at 1024 px. The working-memory estimate
never reserves less."""


def decode_latents(
    vae: StripsVae, latents: torch.Tensor, tile_size: int | None = None, *, seamless: bool = False
) -> torch.Tensor:
    """The image ``(B, 3, H, W)`` of unpacked latents ``(B, C, H/8, W/8)``.

    `tile_size` is `scoped_vae_tiling`'s: None runs one pass, any other value tiles at it (0 for the default size), which
    is one pass too where the tile covers the image. The VAE is the model cache's shared instance, so its tiling state is
    set for this call only. `seamless` as for `runs_in_strips`.
    """
    with scoped_vae_tiling(vae, tile_size):
        return decode(vae, latents, seamless=seamless)


def encode_image(vae: StripsVae, image: torch.Tensor, tile_size: int | None = None) -> DiagonalGaussianDistribution:
    """The latent distribution of an image ``(B, 3, H, W)`` in [-1, 1]; `tile_size` as for `decode_latents`."""
    with scoped_vae_tiling(vae, tile_size):
        return encode(vae, image)


def decode(vae: StripsVae | AutoencoderTiny, latents: torch.Tensor, *, seamless: bool = False) -> torch.Tensor:
    """``vae.decode(latents, return_dict=False)[0]`` under the tiling state `vae` is in, over strips where those run."""
    if runs_in_strips(vae, latents.device, seamless=seamless) and not _splits(vae, latents, vae.tile_latent_min_size):
        return decode_in_strips(vae, latents)
    return vae.decode(latents, return_dict=False)[0]


def encode(vae: StripsVae, image: torch.Tensor) -> DiagonalGaussianDistribution:
    """``vae.encode(image, return_dict=False)[0]`` under the tiling state `vae` is in, over strips where those run."""
    if runs_in_strips(vae, image.device) and not _splits(vae, image, vae.tile_sample_min_size):
        return encode_in_strips(vae, image)
    return vae.encode(image, return_dict=False)[0]


def _splits(vae: StripsVae, x: torch.Tensor, tile: int) -> bool:
    """Whether diffusers splits `x` into tiles of `tile` rows and columns: its own condition."""
    return vae.use_tiling and max(x.shape[-2:]) > tile


def runs_in_strips(vae: torch.nn.Module, device: torch.device, *, seamless: bool = False) -> bool:
    """Whether a single pass of `vae` on `device` runs over strips: an `AutoencoderKL` or `AutoencoderKLFlux2` on a CUDA
    or ROCm GPU, unless the `vae_strips` setting is off.

    `seamless` says that the node wraps the VAE's convolutions around the image (`SeamlessExt`), along one axis or both.
    That replaces their padding, which a strip has to set itself, so such a pass runs whole. The estimates are taken
    before the node wraps them, so the VAE alone does not tell. On the CPU strips measured up to 50 % slower in bf16, and
    on MPS and XPU nothing is measured.
    """
    return (
        get_config().vae_strips
        and device.type == "cuda"
        and not seamless
        and isinstance(vae, (AutoencoderKL, AutoencoderKLFlux2))
        and layers_run_in_strips(vae.config, vae.__class__)
    )


def layers_run_in_strips(config: Mapping[str, Any], vae_class: type[StripsVae]) -> bool:
    """Whether a `vae_class` built from this diffusers config (its `config.json`, or `vae.config`) runs over strips: it
    is built of only the layers the strips run (SiLU and the plain encoder and decoder blocks), none of its four levels
    is wider than the stock VAE's, and its decoder's levels never widen toward the image, as the stock ones do not.

    A key the config omits takes the default of `vae_class.__init__`, which differs between the classes: an
    `AutoencoderKL` with no `block_out_channels` has one level of 64, a FLUX.2 one the four stock widths. A key the
    class has no parameter for is ignored, as diffusers' `from_config` does: an `AutoencoderKL` has no
    `decoder_block_out_channels`, its decoder takes the widths of its encoder.

    The widths keep the working-memory estimate true: `HELD_VALUES_PER_PIXEL` and the shipped `vae.strips` lines are
    the stock widths'. Each tensor a pass holds is as large as the widest of the levels that share it, and grows with
    that level's channels, so levels no wider than the stock ones hold no more than the estimate counts. A decoder
    resnet that widens its input takes a tensor of its own for the shortcut (`_resnet`), which the estimate does not
    count. Any other VAE runs diffusers' pass. Never raises on a width the diffusers config would not accept: such a VAE
    does not run in strips.
    """
    parameters = inspect.signature(vae_class.__init__).parameters

    def value(key: str) -> Any:
        return config.get(key, parameters[key].default) if key in parameters else None

    encoder_widths = value("block_out_channels")
    decoder_widths = value("decoder_block_out_channels") or encoder_widths  # diffusers' own fallback
    return (
        value("act_fn") in ("silu", "swish")
        and set(value("down_block_types")) == {"DownEncoderBlock2D"}
        and set(value("up_block_types")) == {"UpDecoderBlock2D"}
        and _within_stock_widths(encoder_widths)
        and _within_stock_widths(decoder_widths)
        # The decoder runs its levels from the last to the first.
        and list(decoder_widths) == sorted(decoder_widths)
    )


def _within_stock_widths(widths: object) -> bool:
    return (
        isinstance(widths, (list, tuple))
        and len(widths) == len(_STOCK_WIDTHS)
        and all(type(width) is int and 0 < width <= stock for width, stock in zip(widths, _STOCK_WIDTHS, strict=True))
    )


_STOCK_WIDTHS: Final = (128, 256, 512, 512)


@torch.no_grad()
def decode_in_strips(vae: StripsVae, latents: torch.Tensor) -> torch.Tensor:
    """What ``vae.decode(latents, return_dict=False)[0]`` returns, with the memory of a strip."""
    decoder = vae.decoder
    if vae.post_quant_conv is not None:
        latents = vae.post_quant_conv(latents)
    x = decoder.mid_block(decoder.conv_in(latents))
    buffers = _decoder_buffers(decoder, x)
    for i, block in enumerate(decoder.up_blocks):
        # The tensor a block's layers write their intermediate result and their upsampled output into; the next block
        # takes the other one, so a block never writes over what it reads.
        buffer = buffers[(len(decoder.up_blocks) - i) % 2]
        for resnet in block.resnets:
            x = _resnet(x, resnet, buffer)
        for upsampler in block.upsamplers or ():
            x = _upsample(x, upsampler.conv, buffer)
    out = _new_tensor(x, decoder.conv_out.out_channels, x.shape[2], x.shape[3])
    return _norm_silu_conv(x, decoder.conv_norm_out, decoder.conv_out, out)


@torch.no_grad()
def encode_in_strips(vae: StripsVae, image: torch.Tensor) -> DiagonalGaussianDistribution:
    """What ``vae.encode(image, return_dict=False)[0]`` returns, with the memory of a strip."""
    encoder = vae.encoder
    x = _first_conv(image, encoder.conv_in)
    for block in encoder.down_blocks:
        for resnet in block.resnets:
            x = _resnet(x, resnet)
        for downsampler in block.downsamplers or ():
            x = _downsample(x, downsampler.conv)
    moments = encoder.conv_out(encoder.conv_act(encoder.conv_norm_out(encoder.mid_block(x))))
    if vae.quant_conv is not None:
        moments = vae.quant_conv(moments)
    return DiagonalGaussianDistribution(moments)


def _decoder_buffers(decoder: torch.nn.Module, latent_features: torch.Tensor) -> list[torch.Tensor]:
    """The two tensors a decoder's resnets and upsamplers write their intermediate results into, each as large as the
    largest of those for the blocks that share it.

    Without them the allocator keeps the blocks of the lower resolutions, which no later layer can use: 4.6 GiB stay
    reserved in a bf16 decode at 2048 px.
    """
    block_count = len(decoder.up_blocks)
    sizes = [0, 0]
    batch, _, height, width = latent_features.shape
    for i, block in enumerate(decoder.up_blocks):
        channels = [block.resnets[0].conv1.out_channels, *(4 * up.conv.out_channels for up in block.upsamplers or ())]
        parity = (block_count - i) % 2
        sizes[parity] = max(sizes[parity], batch * max(channels) * height * width * 4**i)
    return [latent_features.new_empty(size) for size in sizes]


def _new_tensor(
    like: torch.Tensor, channels: int, height: int, width: int, buffer: torch.Tensor | None = None
) -> torch.Tensor:
    """An uninitialized tensor of `like`'s batch, dtype and device, or a view of the start of `buffer`."""
    shape = (like.shape[0], channels, height, width)
    return like.new_empty(shape) if buffer is None else buffer[: math.prod(shape)].view(shape)


def _row_strips(height: int, elements_per_row: int) -> Iterator[tuple[int, int]]:
    """The ``(start, end)`` rows of the strips of `height` rows that hold `STRIP_ELEMENTS` elements at most, one
    row at least."""
    step = max(1, STRIP_ELEMENTS // elements_per_row)
    for start in range(0, height, step):
        yield start, min(height, start + step)


def _rows_with_halo(x: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Rows `start` to `end` of `x` and the row on each side that exists."""
    return x[:, :, max(0, start - 1) : end + 1]


def _with_padding_rows(rows: torch.Tensor, start: int, end: int, height: int) -> torch.Tensor:
    """`rows`, taken with their halo by `_rows_with_halo`, with the zero row a convolution's padding adds above the
    image's first row and below its last."""
    if start > 0 and end < height:
        return rows  # A pad of nothing would copy them.
    return F.pad(rows, (0, 0, int(start == 0), int(end == height)))


@contextmanager
def _no_row_padding(conv: torch.nn.Conv2d) -> Iterator[None]:
    """`conv` without padding along the rows, for one call: the strip it is given carries its halo. Overriding the
    padding costs less than cropping the halo from a padded output, which is 10 to 20 % slower."""
    padding = conv.padding
    conv.padding = (0, padding[1])
    try:
        yield
    finally:
        conv.padding = padding


def _conv_over_halo(conv: torch.nn.Conv2d, rows: torch.Tensor) -> torch.Tensor:
    with _no_row_padding(conv):
        return conv(rows)


def _scale_and_shift(norm: torch.nn.GroupNorm, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-channel scale and shift that make ``scale * x + shift`` the group norm of `x`, in float32.

    The statistics come first, over the whole image: a strip's own would normalize every strip differently. Each
    strip gives its mean and variance, combined by the law of total variance, which stays exact where a sum of squares
    over an activation with a large mean would cancel.
    """
    batch, channels, height, width = x.shape
    groups = norm.num_groups
    shares, means, variances = [], [], []
    for start, end in _row_strips(height, batch * channels * width):
        variance, mean = torch.var_mean(x[:, :, start:end].float().reshape(batch, groups, -1), dim=2, correction=0)
        shares.append((end - start) / height)
        means.append(mean)
        variances.append(variance)
    # Not the default dtype: `from_pretrained` changes that for the whole process while another thread loads a model.
    share = torch.tensor(shares, dtype=torch.float32, device=x.device)[:, None, None]
    strip_means, strip_variances = torch.stack(means), torch.stack(variances)
    mean = (share * strip_means).sum(0)
    variance = (share * (strip_variances + (strip_means - mean).square())).sum(0)

    def per_channel(statistic: torch.Tensor) -> torch.Tensor:
        return statistic.repeat_interleave(channels // groups, dim=1)[:, :, None, None]

    weight, bias = (p.to(x.device, torch.float32)[None, :, None, None] for p in (norm.weight, norm.bias))
    scale = weight * per_channel((variance + norm.eps).rsqrt())
    return scale, bias - per_channel(mean) * scale


def _norm_silu_conv(
    x: torch.Tensor, norm: torch.nn.GroupNorm, conv: torch.nn.Conv2d, out: torch.Tensor, add: bool = False
) -> torch.Tensor:
    """``conv(silu(norm(x)))`` written into `out` (or added to it), strip by strip. Returns `out`."""
    batch, channels, height, width = x.shape
    scale, shift = _scale_and_shift(norm, x)
    for start, end in _row_strips(height, batch * max(channels, conv.out_channels) * width):
        rows = _rows_with_halo(x, start, end)
        # Computed in float32, the dtype of `scale` and `shift`, and rounded to the activation's as it is written.
        rows = torch.addcmul(shift, rows, scale, out=torch.empty_like(rows))
        rows = _conv_over_halo(conv, _with_padding_rows(F.silu(rows, inplace=True), start, end, height))
        if add:
            out[:, :, start:end].add_(rows)
        else:
            out[:, :, start:end].copy_(rows)
    return out


def _resnet(x: torch.Tensor, resnet: ResnetBlock2D, buffer: torch.Tensor | None = None) -> torch.Tensor:
    """A resnet block: ``shortcut(x) + conv2(silu(norm2(conv1(silu(norm1(x))))))``, with the intermediate result in
    `buffer` where there is one.

    The result is written into `x` where the block has no shortcut, and over `x`'s first channels where its shortcut
    narrows them: `x` is not read again once both convolutions have consumed it, and the shortcut is a 1x1
    convolution, so each strip is read before it is overwritten.
    """
    batch, channels, height, width = x.shape
    out_channels = resnet.conv1.out_channels
    hidden = _norm_silu_conv(x, resnet.norm1, resnet.conv1, _new_tensor(x, out_channels, height, width, buffer))
    if resnet.conv_shortcut is not None:
        shortcut = x[:, :out_channels] if out_channels <= channels else _new_tensor(x, out_channels, height, width)
        for start, end in _row_strips(height, batch * max(channels, out_channels) * width):
            shortcut[:, :, start:end].copy_(resnet.conv_shortcut(x[:, :, start:end]))
        x = shortcut
    return _norm_silu_conv(hidden, resnet.norm2, resnet.conv2, x, add=True)


def _first_conv(image: torch.Tensor, conv: torch.nn.Conv2d) -> torch.Tensor:
    batch, _, height, width = image.shape
    out = _new_tensor(image, conv.out_channels, height, width)
    for start, end in _row_strips(height, batch * conv.out_channels * width):
        rows = _with_padding_rows(_rows_with_halo(image, start, end), start, end, height)
        out[:, :, start:end].copy_(_conv_over_halo(conv, rows))
    return out


def _upsample(x: torch.Tensor, conv: torch.nn.Conv2d, buffer: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbour upsampling by two, then `conv`, into `buffer`."""
    batch, channels, height, width = x.shape
    out = _new_tensor(x, conv.out_channels, 2 * height, 2 * width, buffer)
    for start, end in _row_strips(height, 4 * batch * channels * width):
        rows = F.interpolate(
            _with_padding_rows(_rows_with_halo(x, start, end), start, end, height), scale_factor=2.0, mode="nearest"
        )
        # The upsampled halo rows are the convolution's input rows above and below the strip's.
        out[:, :, 2 * start : 2 * end].copy_(_conv_over_halo(conv, rows[:, :, 1:-1]))
    return out


def _downsample(x: torch.Tensor, conv: torch.nn.Conv2d) -> torch.Tensor:
    """The encoder's strided convolution, which pads one column and one row after the image and none before it. Its
    padding is part of the layer, so the module is called as it is."""
    batch, channels, height, width = x.shape
    out = _new_tensor(x, conv.out_channels, height // 2, width // 2)
    for start, end in _row_strips(height // 2, 2 * batch * channels * width):
        rows = x[:, :, 2 * start : 2 * end + 1]
        missing_rows = 2 * (end - start) + 1 - rows.shape[2]
        out[:, :, start:end].copy_(conv(F.pad(rows, (0, 1, 0, missing_rows))))
    return out
