"""Ideogram 4.6 checkpoints in the layouts they ship in, as the keys of diffusers' ``Ideogram46Transformer2DModel``.

Only the bf16 diffusers folder uses that model's layout. The nf4 and fp8 folders and both ComfyUI single files keep the
original Ideogram one, whose attention is a fused ``attention.qkv`` ``[3 * hidden, hidden]`` and an ``attention.o``,
optionally behind ``model.diffusion_model.``. diffusers' own converter
(``convert_ideogram4_6_transformer_checkpoint_to_diffusers``) renames those and splits the dense ``qkv.weight``. It does
not know the weight's side channel, so a quantized build would keep a scale, marker or nf4 statistics on the fused name
while the three weights it splits into have none: loaded, such a layer is off by its scale, silently. This module runs
the converter and carries the side channel across the split:

- per-row scales (fp8 ``weight_scale``, int8 ``weight_scale``) split at the q/k/v row boundaries; a per-tensor scale and
  a ``comfy_quant`` marker go to all three parts;
- bitsandbytes nf4 weights are packed ``[numel / 2, 1]`` uint8 with one ``absmax`` per 64 weights; q, k and v are equal
  row blocks of whole quantization blocks, so each part takes a third of both, and the ``quant_state`` blob, which names
  the weight's shape, is rewritten for it.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

import torch

from invokeai.backend.quantization.fp8_scaled import split_qkv_sidechannel

_QKV_SIDECHANNEL_RE = re.compile(r"^(?P<prefix>(?:.+\.)?layers\.\d+\.attention)\.qkv\.(?P<rest>(?!weight$).+)$")
_NF4_STATE_SUFFIX = "weight.quant_state.bitsandbytes__nf4"
_PROJECTIONS = ("to_q", "to_k", "to_v")
_PREFIX = "model.diffusion_model."


def _third(value: torch.Tensor, index: int) -> torch.Tensor:
    if value.shape[0] % 3:
        raise ValueError(f"cannot split a fused qkv tensor of shape {tuple(value.shape)} into three rows")
    n = value.shape[0] // 3
    return value[index * n : (index + 1) * n]


def _split_nf4_state(blob: torch.Tensor) -> list[torch.Tensor]:
    """The ``quant_state`` blob of a fused qkv weight as the blobs of its three parts.

    The blob is bitsandbytes' ``pack_dict_to_tensor``: a JSON object as UTF-8 bytes in a uint8 tensor. Only its ``shape``
    differs between the parts.
    """
    state = json.loads(bytes(blob.tolist()).decode("utf-8"))
    shape = state["shape"]
    if len(shape) != 2 or shape[0] % 3:
        raise ValueError(f"cannot split an nf4 qkv weight of shape {shape} into three")
    part = {**state, "shape": [shape[0] // 3, shape[1]]}
    encoded = torch.tensor(list(json.dumps(part).encode("utf-8")), dtype=torch.uint8)
    return [encoded, encoded.clone(), encoded.clone()]


def _split_qkv_entry(prefix: str, rest: str, value: Any) -> list[tuple[str, Any]]:
    """The ``(key, value)`` entries of the three projections a fused ``qkv.<rest>`` becomes."""
    if rest == "weight.absmax":
        parts: tuple[Any, ...] = tuple(_third(value, i) for i in range(3))
    elif rest == "weight.quant_map":
        parts = (value, value, value)
    elif rest == _NF4_STATE_SUFFIX:
        parts = tuple(_split_nf4_state(value))
    elif rest.startswith(("weight_scale", "scale_weight", "input_scale", "scale_input", "comfy_quant")):
        parts = split_qkv_sidechannel(rest, value)
    else:
        raise ValueError(f"{prefix}.qkv.{rest}: no known way to split this tensor between q, k and v")
    return [(f"{prefix}.{name}.{rest}", part) for name, part in zip(_PROJECTIONS, parts, strict=True)]


def convert_ideogram46_state_dict(sd: dict[str, Any]) -> dict[str, Any]:
    """The checkpoint's tensors under ``Ideogram46Transformer2DModel``'s names. Pops what it converts from ``sd``.

    A state dict already in diffusers' layout comes back with only the prefix stripped.
    """
    from diffusers.loaders.single_file_utils import convert_ideogram4_6_transformer_checkpoint_to_diffusers

    fused: list[tuple[str, str, Any]] = []
    for key in list(sd):
        if isinstance(key, str) and (match := _QKV_SIDECHANNEL_RE.match(key)):
            prefix = match["prefix"].removeprefix(_PREFIX)
            fused.append((prefix, match["rest"], sd.pop(key)))

    converted = convert_ideogram4_6_transformer_checkpoint_to_diffusers(sd)
    for prefix, rest, value in fused:
        for key, part in _split_qkv_entry(prefix, rest, value):
            if key in converted:
                raise ValueError(f"{key} is in the checkpoint both fused and split")
            converted[key] = part
    return converted


def convert_ideogram46_layer_paths(layers: Mapping[str, Any]) -> dict[str, Any]:
    """The per-layer header entries (``_quantization_metadata``) keyed by the converted module paths."""
    out: dict[str, Any] = {}
    for path, entry in layers.items():
        path = path.removeprefix(_PREFIX)
        if path.endswith(".attention.qkv"):
            for name in _PROJECTIONS:
                out[f"{path.removesuffix('.qkv')}.{name}"] = entry
        elif path.endswith(".attention.o"):
            out[f"{path.removesuffix('.o')}.to_out.0"] = entry
        elif path.endswith(".attention.comfy_attention"):
            continue
        else:
            out[path] = entry
    return out


def ideogram46_config_from_state_dict(sd: Mapping[str, Any]) -> dict[str, int]:
    """The structural hyperparameters the weights of a converted state dict give, for ``Ideogram46Transformer2DModel``.

    Read from the checkpoint rather than assumed: a finetune that changes the depth or a width would otherwise load
    its first blocks into the released architecture. ``rope_theta``, ``mrope_section`` and ``norm_eps`` leave no trace in
    the weights and keep diffusers' defaults.
    """

    def shape(key: str) -> tuple[int, ...]:
        if key not in sd:
            raise ValueError(f"not an Ideogram 4.6 transformer: '{key}' is missing")
        return tuple(sd[key].shape)

    blocks = {int(m[1]) for key in sd if isinstance(key, str) and (m := re.match(r"layers\.(\d+)\.", key))}
    if not blocks or blocks != set(range(len(blocks))):
        raise ValueError("the checkpoint's transformer blocks are missing or not contiguous")
    hidden, in_channels = shape("input_proj.weight")
    head_dim = shape("layers.0.attention.norm_q.weight")[0]
    return {
        "in_channels": in_channels,
        "ref_in_channels": shape("ref_latent_proj.weight")[1],
        "num_layers": len(blocks),
        "attention_head_dim": head_dim,
        "num_attention_heads": hidden // head_dim,
        "intermediate_size": shape("layers.0.feed_forward.w1.weight")[0],
        "adaln_dim": shape("adaln_proj.weight")[0],
        "llm_features_dim": shape("llm_cond_proj.weight")[1],
    }
