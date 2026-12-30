"""What identification and conversion of a LoRA family share: the shape of a key parse, and the checks every parse runs.

A family's parse reads a state dict's keys (and, to hold a layer to the weight it updates, its shapes) once and sorts
every key into exactly one of three places (`LoRAKeys`): a layer it maps onto, the refused keys that keep the file from
applying in full, or the ignored keys that are known and harmless. Identification judges the file from that sort and
the conversion builds its patch from it, so the two cannot disagree about what a file holds.

The module imports no patch layers or model loaders: the model identification imports it, and the layers import the
model manager's loaders, which import the identification.
"""

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LoRAKeys:
    """A LoRA's keys sorted out by a family's parse.

    `layers` maps each patch layer key, as the conversion emits it (model prefix included), to its source key per value
    key (`lora_down.weight`, `lora_up.weight`, `alpha`, `dora_scale`, `dora_magnitude`, ...). `refused` holds each key
    that keeps the file from applying in full, with why, in words the install queue shows. `ignored` holds each known,
    harmless key that is not applied, with why. Every key of the state dict is in exactly one of the three; a key that
    is no string is refused.
    """

    layers: Mapping[str, Mapping[str, str]]
    refused: Mapping[str, str]
    ignored: Mapping[str, str]


BUNDLED_EMBEDDING = "are textual-inversion embeddings some trainers bundle, which InvokeAI does not use"


def is_bundled_embedding(key: str | int) -> bool:
    """Whether a key is a textual-inversion embedding bundled into the LoRA file (`bundle_emb...`). The loader drops
    these before any conversion, and a parse ignores them."""
    return isinstance(key, str) and key.startswith("bundle_emb")


def lora_layer_value_sets() -> frozenset[frozenset[str]]:
    """Every set of value keys that builds one layer reading all of them: nothing missing, nothing it would ignore.

    The kinds `any_lora_layer_from_state_dict` builds: low-rank, DoRA with either magnitude, LoKR with each operand
    whole or factored, LoHA, and a full diff, which has no rank for an alpha to scale. LyCORIS writes Tucker cores
    (`lokr_t2`, `hada_t1`/`hada_t2`) only for convolution kernels, and the transformers whose probes use these sets
    have only Linears, so a layer with one is refused. No bias key is recognized, so a file with a bias delta is
    refused rather than applied in part.
    """
    low_rank = frozenset({"lora_down.weight", "lora_up.weight"})
    lokr_w1 = (frozenset({"lokr_w1"}), frozenset({"lokr_w1_a", "lokr_w1_b"}))
    lokr_w2 = (frozenset({"lokr_w2"}), frozenset({"lokr_w2_a", "lokr_w2_b"}))
    ranked = [
        low_rank,
        low_rank | {"dora_scale"},
        low_rank | {"dora_magnitude"},
        *(w1 | w2 for w1, w2 in itertools.product(lokr_w1, lokr_w2)),
        frozenset({"hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"}),
    ]
    return frozenset([*ranked, *(layer | {"alpha"} for layer in ranked), frozenset({"diff"})])


def tensor_shape(value: Any) -> tuple[int, ...]:
    return tuple(getattr(value, "shape", ()))


def _product(a: Any, b: Any) -> tuple[int, ...] | None:
    """The shape of `a @ b`, or None unless both are matrices whose inner sizes agree."""
    a_shape, b_shape = tensor_shape(a), tensor_shape(b)
    if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[1] != b_shape[0]:
        return None
    return a_shape[0], b_shape[1]


def update_shape(layer: Mapping[str, Any]) -> tuple[int, ...] | None:
    """The shape of the weight update one layer's values make, or None if they make none.

    A full diff is the update itself; a low-rank (or DoRA) layer's is up @ down; LoHA's the elementwise product of
    two low-rank products, which must agree; LoKR's the Kronecker product of two matrices, each given whole or as a
    low-rank product.
    """
    if "diff" in layer:
        return tensor_shape(layer["diff"])
    if "lora_up.weight" in layer:
        return _product(layer["lora_up.weight"], layer["lora_down.weight"])
    if "hada_w1_a" in layer:
        w1 = _product(layer["hada_w1_a"], layer["hada_w1_b"])
        return w1 if w1 == _product(layer["hada_w2_a"], layer["hada_w2_b"]) else None
    w1 = tensor_shape(layer["lokr_w1"]) if "lokr_w1" in layer else _product(layer["lokr_w1_a"], layer["lokr_w1_b"])
    w2 = tensor_shape(layer["lokr_w2"]) if "lokr_w2" in layer else _product(layer["lokr_w2_a"], layer["lokr_w2_b"])
    if w1 is None or w2 is None or len(w1) != 2 or len(w2) != 2:
        return None
    return w1[0] * w2[0], w1[1] * w2[1]


def _magnitude_fits(layer: Mapping[str, Any], out_features: int, in_features: int, *, fused: bool = False) -> bool:
    """Whether a DoRA layer's magnitude, if it has one, has an entry per row or column of its weight in the
    orientation `DoRALayer` reads it in: PEFT's and ai-toolkit's one per output row, `(out,)` or `(out, 1)`;
    LyCORIS's `dora_scale` one per output row as `(out, 1)` or `(out,)`, otherwise one per input column, `(1, in)` or
    `(in,)`. A fused weight cut into rows (`fused`) survives only a per-row magnitude."""
    if "dora_magnitude" in layer:
        shape = tensor_shape(layer["dora_magnitude"])
        return len(shape) > 0 and shape[0] == out_features and all(size == 1 for size in shape[1:])
    if "dora_scale" in layer:
        # Mirrors `DoRALayer._dora_scale_is_out_dim` (not imported: the layers import the loaders): a 1-D `(out,)` is
        # read per output row, which it is on a non-square layer; on a square one it is the same shape as `(in,)`.
        allowed = (
            {(out_features, 1)} if fused else {(out_features, 1), (1, in_features), (in_features,), (out_features,)}
        )
        return tensor_shape(layer["dora_scale"]) in allowed
    return True


def layer_fits_weight(layer: Mapping[str, Any], weight_shape: tuple[int, int], *, fused: bool = False) -> bool:
    """Whether a layer's values update a weight of this (out_features, in_features): its update has that shape, its
    DoRA magnitude fits it, and its alpha holds one value (loading reads it with `.item()`)."""
    alpha_is_scalar = "alpha" not in layer or math.prod(tensor_shape(layer["alpha"])) == 1
    return (
        update_shape(layer) == weight_shape and _magnitude_fits(layer, *weight_shape, fused=fused) and alpha_is_scalar
    )


def describe_refusal(family: str, refused: Mapping[str, str], next_steps: Mapping[str, str] | None = None) -> str:
    """Why a `family` LoRA does not apply in full: each reason with its count of keys and one of them, then what to
    install instead where a reason has an answer in `next_steps` (reason -> advice)."""
    by_reason: dict[str, list[str]] = {}
    for key, reason in refused.items():
        by_reason.setdefault(reason, []).append(key)
    parts = [f"{len(keys)} key(s) {reason}, e.g. '{sorted(keys)[0]}'" for reason, keys in by_reason.items()]
    advice = [next_steps[reason] for reason in by_reason if next_steps and reason in next_steps]
    return " ".join([f"This {family} LoRA does not apply in full: " + "; ".join(parts) + ".", *advice])
