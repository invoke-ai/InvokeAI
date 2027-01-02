"""Tiny MOSS-TARD engram tables written as the released files are laid out: one `[N, K, 4096]` tensor and the artist
names in the header's `vocab_json`. The names follow the released convention (`naming_convention:
by_artist_no_underscores`): every one starts with `by `, a handle in parentheses stays in them."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

ARTISTS = [
    "by wlop",
    "by chen bin",
    "by mika pikazo",
    "by ask (askzy)",
    "by smile (qd4nsvik)",
    "by ilya kuvshinov",
]
COUNTS = {name: 100 * (i + 1) for i, name in enumerate(ARTISTS)}
DIM = 4096


def vocab_json(artists: list[str], *, sha256: str | None = None) -> str:
    # The reference's recipe, spelled out: sha256 of the compact JSON of {"version", "artists"}.
    payload = json.dumps({"version": 1, "artists": artists}, ensure_ascii=False, separators=(",", ":")).encode()
    return json.dumps(
        {
            "version": 1,
            "num_artists": len(artists),
            "tokens_per_artist": 2,
            "sha256": sha256 if sha256 is not None else hashlib.sha256(payload).hexdigest(),
            "artists": artists,
            "counts": {name: COUNTS.get(name, 1) for name in artists},
        }
    )


def engram_rows(n: int = len(ARTISTS), k: int = 2, dim: int = DIM) -> torch.Tensor:
    """Row `(i, j)` is the constant `10 * i + j + 1`: each vector says which artist and token it is, exact in bf16."""
    values = torch.tensor([[10 * i + j + 1 for j in range(k)] for i in range(n)], dtype=torch.float32)
    return values.unsqueeze(-1).expand(n, k, dim).to(torch.bfloat16).contiguous()


def write_engram_file(
    path: Path,
    *,
    key: str = "weight",
    artists: list[str] | None = None,
    weight: torch.Tensor | None = None,
    metadata: dict[str, str] | None = None,
    extra_tensors: dict[str, torch.Tensor] | None = None,
) -> Path:
    artists = ARTISTS if artists is None else artists
    tensors = {key: engram_rows(len(artists)) if weight is None else weight}
    tensors.update(extra_tensors or {})
    meta = (
        {"vocab_json": vocab_json(artists), "naming_convention": "by_artist_no_underscores"}
        if metadata is None
        else metadata
    )
    save_file(tensors, str(path), metadata=meta)
    return path
