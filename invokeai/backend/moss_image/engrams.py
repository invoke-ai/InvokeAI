"""MOSS-TARD artist engrams: the table, reading it from a safetensors file, and applying artists to a prompt encoding.

MOSS-TARD (https://huggingface.co/lylogummy/MOSS-TARD-v1) fine-tunes MOSS-Image with a table of per-artist "engrams":
K vectors of the text encoder's output space for each of N artists. An engram stands in front of the prompt tokens as
if the encoder had written it, and an attention-logit bias on those tokens sets how strongly the image follows it.

The table is one tensor `[N, K, D]` (released: `[5002, 4, 4096]`, bf16) and the artist names are a JSON document in the
file's `__metadata__` (`vocab_json`). A MOSS-TARD checkpoint carries the table as `moss_engrams.weight` beside the
transformer (`engram.tensor_key` in its metadata says so); the standalone table file stores it as `weight`.

The conditioning follows GumGum10/ComfyUI-MossTard (https://github.com/GumGum10/ComfyUI-MossTard, commit
286d779d86850c5ee606e74428cd21ab7476f8ad, MIT, Copyright (c) 2026 GumGum10 / lylogummy; see `NOTICE.md`),
`mosstard_core/engram_store.py`: `weight_to_bias`, `prompt_length_bias`, `build_engram_prefix` and
`apply_engrams_to_conditioning` in concat mode with the `linear` bias mapping and length compensation 0.45, which are
that node's defaults. The reference's blend mode, log mapping, vector scaling and sidecar vocabulary files are not
ported. The table stays in the stored dtype (the reference widens it to float32), so the prefix is the stored values
cast to the encoding's dtype, and the vocabulary's sha256 mismatch is a warning, as there.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from invokeai.backend.model_manager.model_on_disk import read_safetensors_index, safetensors_meta_state_dict
from invokeai.backend.moss_image.engram_triggers import FuzzyEngramIndex, ResolvedEngram
from invokeai.backend.raw_model import RawModel
from invokeai.backend.util.calc_tensor_size import calc_tensor_size
from invokeai.backend.util.logging import InvokeAILogger

EMBEDDED_ENGRAM_KEY = "moss_engrams.weight"
"""A MOSS-TARD checkpoint's table tensor."""

STANDALONE_ENGRAM_KEY = "weight"
"""The standalone table file's tensor."""

ENGRAM_TENSOR_KEY_METADATA = "engram.tensor_key"
ENGRAM_VOCAB_METADATA = "vocab_json"

ENGRAM_TEXT_DIM = 4096
"""Width of the vectors a table holds: the Qwen3.5-9B hidden size MOSS-Image conditions on."""

LENGTH_COMPENSATION = 0.45
"""ComfyUI-MossTard's `length_comp` default."""
LENGTH_REFERENCE_TOKENS = 64
LENGTH_BIAS_CAP = 0.85

_BIAS_EPSILON = 1e-6

_MAX_PROMPT_COUNT = 2**63 - 1
"""Above any real count, and well inside what `math.log1p` can take."""

_TABLE_DTYPES = frozenset(
    {torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2}
)
"""The dtypes an engram table may be stored in."""

logger = InvokeAILogger.get_logger(__name__)


class ArtistEngramTable(RawModel):
    """A MOSS-TARD engram table in RAM: `weight [N, K, D]`, the artist names and the search over them.

    Stays on the CPU in the dtype it is stored in: it is read a few rows at a time into the prompt encoding and never
    computes anything, so `to` does nothing.
    """

    def __init__(self, weight: torch.Tensor, artists: list[str], counts: Mapping[str, int] | None = None) -> None:
        if weight.ndim != 3 or weight.shape[0] != len(artists):
            raise ValueError(
                f"An engram table is [artists, tokens, dim] with a name per row, got {tuple(weight.shape)}."
            )
        self.weight = weight
        self.index = FuzzyEngramIndex(artists, dict(counts or {}))

    def to(self, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        return None

    def calc_size(self) -> int:
        return calc_tensor_size(self.weight)


@dataclass(frozen=True)
class EngramTableHeader:
    """What a safetensors header says about a file's engram table, without reading the table."""

    key: str
    artists: list[str]
    counts: dict[str, int]


def engram_tensor_key(keys: Sequence[str], metadata: Mapping[str, str]) -> str | None:
    """The tensor holding the table: the metadata's `engram.tensor_key`, else `moss_engrams.weight`, else `weight`."""
    named = metadata.get(ENGRAM_TENSOR_KEY_METADATA)
    for candidate in (named, EMBEDDED_ENGRAM_KEY, STANDALONE_ENGRAM_KEY):
        if candidate and candidate in keys:
            return candidate
    return None


def _vocab_sha256(artists: list[str], version: int) -> str:
    payload = json.dumps({"version": version, "artists": artists}, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_engram_vocab(vocab_json: str, what: str) -> tuple[list[str], dict[str, int]]:
    """The artist names and their prompt counts from a `vocab_json` document.

    A count is a JSON integer from 0 to 2**63 - 1. An entry with anything else (a negative number, a boolean, a float
    such as 3.0, NaN or an infinity, a string) is left out, so that artist has no count; the other entries stay. Counts
    only order and break ties between artists a search finds, so none of them is worth refusing the file for.

    A sha256 that does not match the names is logged, not refused: the names are what the rows mean, whatever tool
    computed the hash.
    """
    try:
        document: Any = json.loads(vocab_json)
    except (ValueError, RecursionError) as e:  # bad JSON, or JSON nested past the interpreter's limit
        raise ValueError(f"{what}: its vocab_json is not valid JSON ({e}).") from e
    if not isinstance(document, dict) or not isinstance(document.get("artists"), list) or not document["artists"]:
        raise ValueError(f"{what}: its vocab_json has no list of artists.")
    artists = [str(name) for name in document["artists"]]
    raw_counts = document.get("counts")
    counts: dict[str, int] = {}
    if isinstance(raw_counts, dict):
        # `type`, not `isinstance`: a JSON `true` is a `bool`, which is an `int`.
        counts = {
            str(name): count
            for name, count in raw_counts.items()
            if type(count) is int and 0 <= count <= _MAX_PROMPT_COUNT
        }
    expected = document.get("sha256")
    if isinstance(expected, str) and expected:
        try:
            version = int(document.get("version", 1))
        except (TypeError, ValueError, OverflowError):
            version = 1
        actual = _vocab_sha256(artists, version)
        if actual != expected:
            logger.warning(
                f"{what}: its artist list does not match the sha256 it declares ({expected[:10]} vs {actual[:10]})."
            )
    return artists, counts


def read_engram_header(
    tensors: Mapping[str, torch.Tensor], metadata: Mapping[str, str], what: str
) -> EngramTableHeader:
    """Locate and check a file's engram table from its tensors' shapes and dtypes and its metadata.

    `tensors` may be `meta` tensors: no values are read. Raises ValueError, naming `what`, if the file has no table,
    no `vocab_json`, a table that is not `[N, K, D]` with one row per artist, a table with no vectors per artist
    (`K == 0`), a table whose vectors are not `ENGRAM_TEXT_DIM` wide, or a table that is not stored as floats.
    """
    key = engram_tensor_key(list(tensors), metadata)
    if key is None:
        raise ValueError(
            f"{what} has no engram table: none of {ENGRAM_TENSOR_KEY_METADATA}, {EMBEDDED_ENGRAM_KEY!r} or "
            f"{STANDALONE_ENGRAM_KEY!r} is a tensor in it."
        )
    vocab_json = metadata.get(ENGRAM_VOCAB_METADATA)
    if not vocab_json:
        raise ValueError(
            f"{what} has an engram table but no {ENGRAM_VOCAB_METADATA} in its metadata to name the artists."
        )
    artists, counts = parse_engram_vocab(vocab_json, what)
    shape = tuple(tensors[key].shape)
    if len(shape) != 3:
        raise ValueError(f"{what}: the engram table {key!r} must be [artists, tokens, dim], not {list(shape)}.")
    if shape[0] != len(artists):
        raise ValueError(f"{what}: the engram table {key!r} has {shape[0]} rows for {len(artists)} artists.")
    if shape[1] == 0:
        # Nothing to put in front of a prompt: its artist triggers would be cut out and nothing applied.
        raise ValueError(f"{what}: the engram table {key!r} is {list(shape)}, zero tokens per artist.")
    if shape[2] != ENGRAM_TEXT_DIM:
        raise ValueError(
            f"{what}: the engram table {key!r} is {shape[2]} wide, not the {ENGRAM_TEXT_DIM} MOSS-Image reads."
        )
    if tensors[key].dtype not in _TABLE_DTYPES:
        raise ValueError(f"{what}: the engram table {key!r} is {tensors[key].dtype}, not a floating-point table.")
    return EngramTableHeader(key=key, artists=artists, counts=counts)


def engram_table_key(path: Path) -> str | None:
    """The tensor of a safetensors file that holds its engram table, if it has one.

    Reads the header only. `safe_open` would map the whole checkpoint, which Windows charges against commit.
    """
    header, metadata = read_safetensors_index(path)
    return engram_tensor_key(list(header), metadata or {})


def engram_table_bytes(path: Path) -> int:
    """The bytes of the engram table a safetensors file holds, from its header; 0 if it has none."""
    key = engram_table_key(path)
    return 0 if key is None else calc_tensor_size(safetensors_meta_state_dict(path)[key])


def load_artist_engram_table(path: Path) -> ArtistEngramTable:
    """Read the engram table, and nothing else, from a MOSS-TARD checkpoint or a standalone table file.

    The tensor is read with `pread`, so it owns its memory and no mapping keeps the (10 GB) checkpoint open.
    """
    what = f"Engram file {path.name}"
    with safe_open(path, framework="pt", device="cpu", backend="pread") as f:
        metadata = dict(f.metadata() or {})
        header = read_engram_header(safetensors_meta_state_dict(path), metadata, what)
        weight = f.get_tensor(header.key)
    return ArtistEngramTable(weight, header.artists, header.counts)


def weight_to_bias(weight: float) -> float:
    """The attention-logit bias an artist weight asks for: none at 1, `2 * (w - 1)` otherwise (the `linear` mapping)."""
    if abs(weight - 1.0) <= _BIAS_EPSILON:
        return 0.0
    return 2.0 * (weight - 1.0)


def prompt_length_bias(encoded_tokens: int) -> float:
    """Extra bias that keeps a long prompt from diluting the engrams: log-scaled past 64 tokens, capped at 0.85."""
    ratio = max(encoded_tokens / LENGTH_REFERENCE_TOKENS, 1.0)
    return min(LENGTH_BIAS_CAP, LENGTH_COMPENSATION * math.log(ratio))


def select_artist_rows(table: ArtistEngramTable, artists: Sequence[ResolvedEngram]) -> torch.Tensor:
    """The artists' engrams `(P, K, D)`, in the given order, as a copy that outlives the table."""
    rows = torch.tensor([artist.index for artist in artists], dtype=torch.long)
    return table.weight.index_select(0, rows)


def apply_artist_engrams(
    prompt_embeds: torch.Tensor,
    artist_rows: torch.Tensor,
    artists: Sequence[ResolvedEngram],
    strength: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Put the artists' engrams in front of an encoded prompt.

    `prompt_embeds` is the encoder output `(L, D)` for the chat-templated prompt, `artist_rows` the artists' engrams
    `(P, K, D)` from `select_artist_rows`, and `artists` is the non-empty list they were selected for. Returns
    `(P * K + L, D)` embeddings, the artists' K vectors each in the given order followed by the prompt, and a float32
    `(P * K + L,)` attention bias, or None when no token's bias differs from 0. Each artist's tokens get
    `weight_to_bias(weight * strength)` plus the length bias of `L`; the prompt's own tokens get 0.
    """
    prefix = artist_rows.reshape(-1, artist_rows.shape[-1]).to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)

    length_bias = prompt_length_bias(prompt_embeds.shape[0])
    k = artist_rows.shape[1]
    prefix_bias = [weight_to_bias(artist.weight * strength) + length_bias for artist in artists for _ in range(k)]

    embeds = torch.cat([prefix, prompt_embeds], dim=0)
    if all(abs(bias) <= _BIAS_EPSILON for bias in prefix_bias):
        return embeds, None
    bias = torch.zeros(embeds.shape[0], dtype=torch.float32)
    bias[: len(prefix_bias)] = torch.tensor(prefix_bias, dtype=torch.float32)
    return embeds, bias.to(device=prompt_embeds.device)
