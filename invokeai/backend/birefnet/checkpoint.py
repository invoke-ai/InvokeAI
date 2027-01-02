"""What a BiRefNet checkpoint is, read from its tensor names and shapes: which backbone it carries, whether it is a
whole BiRefNet, and the module it loads into.

Every released BiRefNet (General, HR, Matting, Portrait, Dynamic, DIS, COD, HRSOD, Lite, ...) is one network in one
configuration; only the backbone differs. Two Swin backbones are supported: Swin-L (the General family) and Swin-T (the
lite one). A BiRefNet with a Swin-S or Swin-B backbone is refused with a message naming the supported ones. One with a
PVTv2, ResNet, VGG or DINO backbone does not have the Swin names the anchor keys look for, so it is not recognized as a
BiRefNet at all: a single file is left to the other configs (it installs as unknown), and a Hugging Face folder of it is
refused for not holding every part of a BiRefNet.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import TypeVar

import torch

from invokeai.backend.birefnet.modeling_birefnet import BiRefNet, SwinTransformer, WindowAttention

T = TypeVar("T")

# A checkpoint saved from a `torch.compile`d or DataParallel-wrapped module carries these in front of every name.
_WRAPPER_PREFIXES = ("_orig_mod.", "module.")

# One key of each part of the network. A whole BiRefNet has all of them; the backbone alone, or a file of another
# family that happens to carry a Swin backbone under `bb.`, does not.
ANCHOR_KEYS = frozenset(
    {
        "bb.patch_embed.proj.weight",
        "bb.norm3.weight",
        "squeeze_module.0.conv_in.weight",
        "decoder.decoder_block4.dec_att.aspp1.atrous_conv.regular_conv.weight",
        "decoder.conv_out1.0.weight",
    }
)

# The floating-point dtypes a checkpoint may store its weights in; the loader casts them to the compute dtype.
STORAGE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# The ids stay strings: they come from tensor names that may be anything, and nothing here is sized by one.
_BLOCK_KEY = re.compile(r"^bb\.layers\.(\d+)\.blocks\.(\d+)\.")
_STAGES = ("0", "1", "2", "3")
_POSITION_INDEX = ".attn.relative_position_index"


def clipped(value: object, limit: int = 100) -> str:
    """`value` as text for a message, cut at `limit` characters: names and shapes come from files nobody vetted."""
    text = str(value)
    return text if len(text) <= limit else f"{text[:limit]}... ({len(text)} characters)"


class UnsupportedBackboneError(ValueError):
    """A BiRefNet checkpoint whose backbone is not one of `BACKBONES`."""


class MalformedCheckpointError(ValueError):
    """A BiRefNet checkpoint with a tensor whose shape no BiRefNet has."""


@dataclass(frozen=True)
class BackboneSpec:
    """A Swin Transformer backbone, as upstream's `swin_v1_*` constructors define them."""

    name: str
    embed_dim: int
    depths: tuple[int, int, int, int]
    num_heads: tuple[int, int, int, int]
    window_size: int
    family: str = ""
    """The releases that carry this backbone, for messages."""

    @property
    def lateral_channels(self) -> list[int]:
        """The widths of the four stages, deepest first (before the decoder's multi-scale doubling)."""
        return [self.embed_dim * 8, self.embed_dim * 4, self.embed_dim * 2, self.embed_dim]


BACKBONES: dict[str, BackboneSpec] = {
    spec.name: spec
    for spec in (
        BackboneSpec("swin_v1_t", 96, (2, 2, 6, 2), (3, 6, 12, 24), 7, "BiRefNet_lite"),
        BackboneSpec(
            "swin_v1_l",
            192,
            (2, 2, 18, 2),
            (6, 12, 24, 48),
            12,
            "General, HR, Matting and the other full-size releases",
        ),
    )
}


def strip_wrapper_prefixes(name: object) -> str:
    """`name` without the `_orig_mod.` and `module.` prefixes a wrapped module's names carry."""
    # An offset, not repeated slicing: a name of many prefixes would copy the rest of it for each one.
    text = str(name)
    start = 0
    while prefix := next((p for p in _WRAPPER_PREFIXES if text.startswith(p, start)), None):
        start += len(prefix)
    return text[start:]


def normalize_keys(state_dict: Mapping[str, T]) -> dict[str, T]:
    """The state dict with the `_orig_mod.` and `module.` prefixes a wrapped module's names carry removed.

    Raises:
        ValueError: Two names become the same.
    """
    normalized: dict[str, T] = {}
    for key, value in state_dict.items():
        stripped = strip_wrapper_prefixes(key)
        if stripped in normalized:
            raise ValueError(f"the names '{clipped(key)}' and '{clipped(stripped)}' are the same tensor")
        normalized[stripped] = value
    return normalized


def has_birefnet_layout(normalized: Mapping[str, object]) -> bool:
    """Whether the (normalized) names include every part of a whole BiRefNet."""
    return ANCHOR_KEYS <= normalized.keys()


def backbone_from_state_dict(normalized: Mapping[str, torch.Tensor]) -> BackboneSpec:
    """The supported backbone a whole BiRefNet's tensors describe.

    Raises:
        MalformedCheckpointError: The patch embedding is not a convolution kernel.
        UnsupportedBackboneError: The width and depth of the Swin stages match none of `BACKBONES`, or a block
            belongs to a stage a Swin backbone does not have.
    """
    patch_embed = normalized["bb.patch_embed.proj.weight"]
    if patch_embed.ndim != 4:
        raise MalformedCheckpointError(
            f"'bb.patch_embed.proj.weight' is {clipped(tuple(patch_embed.shape))}, a Swin patch embedding has four dimensions"
        )
    embed_dim = int(patch_embed.shape[0])
    blocks_per_stage: dict[str, set[str]] = {stage: set() for stage in _STAGES}
    for key in normalized:
        if match := _BLOCK_KEY.match(key):
            stage, block = match.groups()
            if stage not in blocks_per_stage:
                raise UnsupportedBackboneError(
                    f"its backbone has a stage '{stage[:20]}' where a Swin backbone has stages 0 to 3"
                )
            blocks_per_stage[stage].add(block)
    depths = tuple(len(blocks_per_stage[stage]) for stage in _STAGES)
    for spec in BACKBONES.values():
        if spec.embed_dim == embed_dim and spec.depths == depths:
            return spec
    supported = "; ".join(
        f"{s.name} ({s.family}: width {s.embed_dim}, depths {list(s.depths)})" for s in BACKBONES.values()
    )
    raise UnsupportedBackboneError(
        f"its backbone (Swin width {embed_dim}, stage depths {list(depths)}) is not supported; supported: {supported}"
    )


def build_birefnet(spec: BackboneSpec) -> BiRefNet:
    """An uninitialized BiRefNet with `spec`'s backbone, on the current default device (use `torch.device('meta')`)."""
    backbone = SwinTransformer(
        embed_dim=spec.embed_dim,
        depths=list(spec.depths),
        num_heads=list(spec.num_heads),
        window_size=spec.window_size,
    )
    return BiRefNet(backbone, spec.lateral_channels)


@lru_cache(maxsize=len(BACKBONES) + 4)
def expected_tensors(spec: BackboneSpec) -> Mapping[str, tuple[tuple[int, ...], bool]]:
    """The state dict `spec`'s network has, by name: each tensor's shape, and whether it is floating point (the
    batch-norm counters and the Swin relative-position indices are integers). Read-only: the mapping is cached."""
    with torch.device("meta"):
        model = build_birefnet(spec)
    return MappingProxyType(
        {name: (tuple(tensor.shape), tensor.is_floating_point()) for name, tensor in model.state_dict().items()}
    )


def largest_position_index(spec: BackboneSpec) -> int:
    """The largest relative-position index of a window: it indexes a table of (2 * window - 1) ** 2 entries."""
    return (2 * spec.window_size - 1) ** 2 - 1


def state_dict_problem(spec: BackboneSpec, normalized: Mapping[str, torch.Tensor]) -> str | None:
    """Why `normalized` is not exactly `spec`'s state dict (names, shapes, floating or integer), or None if it is.
    Only names, shapes and dtypes are read, so meta tensors are enough."""
    expected = expected_tensors(spec)
    missing = sorted(expected.keys() - normalized.keys())
    unexpected = sorted(normalized.keys() - expected.keys())
    if missing or unexpected:
        parts = []
        if missing:
            parts.append(f"{len(missing)} tensor(s) missing (e.g. {clipped(missing[:2])})")
        if unexpected:
            parts.append(f"{len(unexpected)} unexpected (e.g. {clipped(unexpected[:2])})")
        return f"{' and '.join(parts)} for {spec.name}"
    for name, (shape, is_float) in expected.items():
        tensor = normalized[name]
        if tuple(tensor.shape) != shape:
            return f"'{name}' is {clipped(tuple(tensor.shape))}, {spec.name} has {shape}"
        if tensor.is_floating_point() != is_float or (is_float and tensor.dtype not in STORAGE_DTYPES):
            return f"'{name}' is stored as {tensor.dtype}, which {spec.name} does not have there"
        if not is_float and (tensor.dtype == torch.bool or tensor.is_complex()):
            return f"'{name}' is stored as {tensor.dtype}, which {spec.name} does not have there"
        if name.endswith(_POSITION_INDEX) and torch.iinfo(tensor.dtype).max < largest_position_index(spec):
            return f"'{name}' is stored as {tensor.dtype}, which cannot hold the indices of a {spec.window_size} window"
    return None


def checked_position_indices(spec: BackboneSpec, state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """`state_dict` with Swin's relative-position indices checked and as the network has them (int64).

    The indices are stored in the file and index a table: a corrupt one is an out-of-bounds gather, which on CUDA is a
    device-side assert that poisons the context. They are a function of the window size, so each is compared with the
    one the window computes. A file may store the right values in a narrower integer type; an int16 index fails the
    first forward and a uint8 one is read as a mask, so the checked indices replace them. The loader takes its weights
    from this result.

    Raises:
        ValueError: An index is not an integer tensor, or differs from the computed one.
    """
    window = spec.window_size
    expected = WindowAttention(dim=1, window_size=(window, window), num_heads=1).relative_position_index
    checked = dict(state_dict)
    for name, tensor in state_dict.items():
        if not name.endswith(_POSITION_INDEX):
            continue
        if tensor.is_floating_point() or tensor.is_complex():
            raise ValueError(f"'{clipped(name)}' is stored as {tensor.dtype}, not as integers")
        if tensor.shape != expected.shape or not torch.equal(tensor.cpu().to(torch.int64), expected):
            raise ValueError(f"'{clipped(name)}' is not the relative-position index of a {window}x{window} window")
        checked[name] = expected.clone()
    return checked
