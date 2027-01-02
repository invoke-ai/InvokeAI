"""Artist triggers in a MOSS-Image prompt: which MOSS-TARD engram a prompt asks for, and the prompt without them.

Ported from GumGum10/ComfyUI-MossTard (https://github.com/GumGum10/ComfyUI-MossTard, commit
286d779d86850c5ee606e74428cd21ab7476f8ad, MIT, Copyright (c) 2026 GumGum10 / lylogummy; see `NOTICE.md`),
`mosstard_core/fuzzy_tokenizer.py`: the name normalisation, the trigram/alias/Damerau-Levenshtein search
(`FuzzyEngramIndex.search`), `resolve_one` (explicit `by`/`@`/angle names), `resolve_bare` (collision-safe bare names
and the stopword list) and `tokenize_prompt_inline` (the trigger syntaxes). Scores, thresholds and the stopword list
are the reference's, so a prompt resolves to the same artists in both programs.

The triggers, in the order the reference tries them:

1. `<artist:name[:w]>`, `<engram:...>`, `<tag:...>`, `<mosstard:...>`
2. `(@name:w)`, `(by name:w)` / `(artist name:w)`
3. each comma- or line-separated segment: `by name`, `artist: name`, `@name`, `name:w`, and a bare name.

Deliberate differences from the reference:

- The reference rebuilds the prompt from the segments it kept, so it joins everything with ", " and drops newlines.
  Here only the matched spans leave the prompt, each with the one separator (a comma, or the line break of a line it
  empties) that belonged to it; everything else stays verbatim, and a prompt without a match is returned as it is.
- A segment that is just `@` matches nothing. The reference answers it with its most popular artist.
- A prompt that is a JSON object (a MOSS layout) is read in its `"caption"` strings only: see `tokenize_prompt`.
- A trigger broken across a removed span is not rejoined: a segment is judged on the text left after the
  `<...>`/`(@...)`/`(by ...)` spans are cut out of it, as in the reference.
"""

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from invokeai.backend.moss_image.layout import CODE_FENCE

_OUTER_WEIGHT_RE = re.compile(r"^\(\s*(.+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)$")
_TRAILING_WEIGHT_RE = re.compile(r"^(.+?)\s*:\s*([0-9]*\.?[0-9]+)$")
_PAREN_GROUP_RE = re.compile(r"\(([^()]+)\)")
_BY_PREFIX_RE = re.compile(r"^(?:by\s+|by\s*:\s*|artist\s*:\s*|style(?:\s+of)?\s*:\s*)(.+)$", re.IGNORECASE)
_ANGLE_TAG_RE = re.compile(
    r"<(?:engram|artist|tag|mosstard)\s*:\s*([^:>]+?)(?:\s*:\s*([0-9]*\.?[0-9]+))?\s*>",
    re.IGNORECASE,
)
_WEIGHTED_AT_RE = re.compile(r"\(\s*@([^():,\n]+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)")
_WEIGHTED_BY_RE = re.compile(
    r"\(\s*(?:by|artist)\s+([^():,\n]+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)",
    re.IGNORECASE,
)
# The line boundaries of `str.splitlines()`, which the reference splits on.
_LINE_BREAK_RE = re.compile(r"(\r\n|[\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029])")
# A JSON string with its quotes, or a character that separates JSON tokens.
_JSON_TOKEN_RE = re.compile(r'"(?:[^"\\]|\\.)*"|[:,\[\]{}]')

DEFAULT_FUZZY_THRESHOLD = 0.74
"""ComfyUI-MossTard's default for explicit (`by`, `@`, angle) triggers."""

# Common short English / booru / franchise words that must never match as a bare handle alias.
_BARE_COMMON_STOPWORDS = frozenset(
    {
        "1girl", "2girls", "3girls", "1boy", "2boys", "solo", "smile", "blush", "wink", "grin",
        "posing", "pose", "v", "masterpiece", "best quality", "absurdres", "highres", "newest",
        "white background", "simple background", "grey background", "black background", "blue sky",
        "sky", "cloud", "water", "fire", "ice", "wind", "rain", "snow", "moon", "sun", "star",
        "night", "day", "sunset", "morning", "beach", "ocean", "forest", "tree", "flower", "rose",
        "lily", "sakura", "cherry", "apple", "peach", "lemon", "orange", "milk", "tea", "coffee",
        "cake", "candy", "chocolate", "strawberry", "food", "cup", "book", "chair", "bed", "window",
        "shirt", "white shirt", "long white shirt", "long shirt", "dress", "skirt", "shorts",
        "pants", "jacket", "coat", "hoodie", "sweater", "vest", "apron", "kimono", "bikini",
        "swimsuit", "leotard", "bodysuit", "lingerie", "panties", "bra", "underwear", "socks",
        "thighhighs", "pantyhose", "kneehighs", "boots", "shoes", "sandals", "gloves", "hat",
        "bow", "ribbon", "choker", "collar", "necklace", "earrings", "glasses", "sunglasses",
        "mask", "scarf", "cape", "armor", "sword", "gun", "weapon", "wings", "tail", "horns",
        "halo", "ears", "cat", "dog", "fox", "wolf", "bunny", "rabbit", "bear", "bird", "fish",
        "maid", "witch", "angel", "demon", "elf", "vampire", "nurse", "knight", "ninja", "samurai",
        "blue", "red", "green", "pink", "purple", "black", "white", "gold", "silver", "grey",
        "gray", "brown", "blonde", "yellow", "aqua", "cyan", "magenta", "dark", "light", "shadow",
        "nude", "nsfw", "sfw", "yuri", "yaoi", "bara", "chibi", "sketch", "lineart", "monochrome",
        "greyscale", "watercolor", "portrait", "full body", "upper body", "cowboy shot",
        "close-up", "from behind", "from side", "from above", "from below", "looking at viewer",
        "open mouth", "closed eyes", "closed mouth", "long hair", "short hair", "medium hair",
        "very long hair", "twintails", "ponytail", "braid", "bangs", "ahoge", "sidelocks",
        "blue eyes", "red eyes", "green eyes", "yellow eyes", "purple eyes", "brown eyes",
        "black hair", "blonde hair", "brown hair", "blue hair", "pink hair", "white hair",
        "silver hair", "red hair", "green hair", "purple hair", "orange hair", "grey hair",
        "genshin", "genshin impact", "touhou", "hololive", "blue archive", "arknights", "fate",
        "azur lane", "nikke", "pokemon", "vocaloid", "honkai", "honkai star rail", "zenless zone zero",
        "miku", "hatsune miku", "furina", "hu tao", "ganyu", "raiden", "raiden shogun",
        "asuka", "rei", "rin", "rem", "ram", "saber", "alice", "sakuya", "reimu", "marisa",
        "style", "artist", "official", "original", "comic", "manga", "anime", "photo", "3d",
        "dragon", "tomato", "qr code", "qrcode", "tulip", "circle", "ketchup", "takoyaki",
        "nightcap", "magnet", "maneki-neko", "manekineko", "fish boy", "distortion", "hanetsuki",
        "artist name", "artist request", "artist logo", "artist collaboration",
        "taco", "barbarian", "watering", "toy block", "flippers", "koala", "asacoco",
        "2010", "november", "plum", "plank", "nightmare", "spice", "michiyuki", "maze",
    }
)  # fmt: skip


def normalize_text(s: str) -> str:
    """Lowercase, strip a leading `@` / `by ` / `artist:`, and normalise `_` and runs of spaces."""
    s = (s or "").strip().lower()
    s = s.replace("\\(", "(").replace("\\)", ")").replace("\\_", "_")
    if s.startswith("@"):
        s = s[1:].strip()
    m = _BY_PREFIX_RE.match(s)
    if m:
        s = m.group(1).strip()
    s = s.replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def compact_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def char_trigrams(s: str) -> set[str]:
    if not s:
        return set()
    padded = f"  {s} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def damerau_levenshtein(a: str, b: str, max_dist: int = 8) -> int:
    """Optimal-string-alignment distance, or `max_dist + 1` once it is certain to exceed `max_dist`."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2 = list(range(lb + 1))
    prev1 = list(range(lb + 1))
    curr = [0] * (lb + 1)
    for i in range(1, la + 1):
        curr[0] = i
        ai = a[i - 1]
        row_min = i
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(prev1[j] + 1, curr[j - 1] + 1, prev1[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, prev2[j - 2] + cost)
            curr[j] = val
            row_min = min(row_min, val)
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev1, curr = prev1, curr, prev2
    return prev1[lb]


def subsequence_score(q: str, target: str) -> float:
    if not q or not target or len(q) > len(target):
        return 0.0
    qi = 0
    first = -1
    last = -1
    for ti, ch in enumerate(target):
        if ch == q[qi]:
            if first < 0:
                first = ti
            last = ti
            qi += 1
            if qi == len(q):
                break
    if qi != len(q):
        return 0.0
    span = max(1, last - first + 1)
    return 0.55 * (len(q) / float(span)) + 0.45 * (len(q) / float(len(target)))


@dataclass(frozen=True)
class ResolvedEngram:
    """One artist a prompt asked for."""

    raw: str
    name: str
    index: int
    weight: float
    score: float
    match_kind: str
    """`exact`, `handle`, `alias`, `token_swap`, `prefix` or `fuzzy`."""


class FuzzyEngramIndex:
    """Inverted-trigram, alias and Damerau-Levenshtein search over a table's artist names."""

    def __init__(self, names: list[str], counts: dict[str, int] | None = None) -> None:
        self.names = list(names)
        self.counts = dict(counts or {})

        self.by_exact: dict[str, int] = {}
        self.by_norm: dict[str, int] = {}
        self.by_compact: dict[str, int] = {}
        self.by_token_bag: dict[tuple[str, ...], int] = {}
        # Both the prefix before a parenthetical and the text inside it: explicit `by`/`@` triggers only.
        self.by_alias: dict[str, list[int]] = defaultdict(list)
        # Only the disambiguator inside `(...)`, e.g. `askzy` in `ask (askzy)`: also safe for bare names.
        self.by_paren_handle: dict[str, list[int]] = defaultdict(list)
        self.trigrams: dict[str, list[int]] = defaultdict(list)

        self._entry_norm: list[str] = []
        self._entry_compact: list[str] = []
        self._entry_trigrams: list[set[str]] = []
        self._entry_tokens: list[tuple[str, ...]] = []
        self._max_log_count = max(1.0, math.log1p(max(self.counts.values(), default=1)))

        for idx, name in enumerate(self.names):
            low = name.lower().strip()
            norm = normalize_text(name)
            comp = compact_key(norm)
            toks = tuple(sorted(t for t in re.split(r"[^a-z0-9]+", norm) if t))
            tgs = char_trigrams(comp)

            self.by_exact[low] = idx
            self.by_norm.setdefault(norm, idx)
            if comp:
                self.by_compact.setdefault(comp, idx)
            if toks:
                self.by_token_bag.setdefault(toks, idx)

            base_no_paren = _PAREN_GROUP_RE.sub("", norm).strip()
            if base_no_paren and base_no_paren != norm:
                self.by_alias[base_no_paren].append(idx)
                bc = compact_key(base_no_paren)
                if bc:
                    self.by_alias[bc].append(idx)

            for grp in _PAREN_GROUP_RE.findall(norm):
                g_clean = grp.strip()
                if not g_clean:
                    continue
                self.by_alias[g_clean].append(idx)
                gc = compact_key(g_clean)
                if gc:
                    self.by_alias[gc].append(idx)
                if len(g_clean) >= 4 and g_clean not in _BARE_COMMON_STOPWORDS:
                    if idx not in self.by_paren_handle[g_clean]:
                        self.by_paren_handle[g_clean].append(idx)
                    if gc and len(gc) >= 4 and gc != g_clean and gc not in _BARE_COMMON_STOPWORDS:
                        if idx not in self.by_paren_handle[gc]:
                            self.by_paren_handle[gc].append(idx)

            for tg in tgs:
                self.trigrams[tg].append(idx)

            self._entry_norm.append(norm)
            self._entry_compact.append(comp)
            self._entry_trigrams.append(tgs)
            self._entry_tokens.append(toks)

    def _pop_bonus(self, idx: int) -> float:
        c = self.counts.get(self.names[idx], 0)
        return 0.025 * (math.log1p(max(0, c)) / self._max_log_count)

    def _score_candidate(
        self, q_norm: str, q_comp: str, q_toks: tuple[str, ...], q_tgs: set[str], idx: int
    ) -> tuple[float, str]:
        e_norm = self._entry_norm[idx]
        e_comp = self._entry_compact[idx]
        e_toks = self._entry_tokens[idx]

        if q_norm == e_norm or (q_comp and q_comp == e_comp):
            return 1.0, "exact"
        if q_toks and q_toks == e_toks:
            return 0.96, "token_swap"
        if e_norm.startswith(q_norm) or (q_comp and e_comp.startswith(q_comp)):
            cov = len(q_comp) / max(1, len(e_comp))
            return 0.86 + 0.10 * cov, "prefix"

        e_tgs = self._entry_trigrams[idx]
        inter = len(q_tgs & e_tgs)
        dice = (2.0 * inter) / max(1, len(q_tgs) + len(e_tgs))

        max_len = max(len(q_comp), len(e_comp), 1)
        dist = damerau_levenshtein(q_comp, e_comp, max_dist=max(4, max_len // 2))
        dl_sim = max(0.0, 1.0 - dist / float(max_len))

        tok_sim = 0.0
        if q_toks and e_toks:
            hits = []
            for qt in q_toks:
                best_t = 0.0
                for et in e_toks:
                    ml = max(len(qt), len(et), 1)
                    d = damerau_levenshtein(qt, et, max_dist=max(2, ml // 2))
                    s = max(0.0, 1.0 - d / float(ml))
                    if et.startswith(qt) and len(qt) >= 2:
                        s = max(s, 0.85)
                    best_t = max(best_t, s)
                hits.append(best_t)
            tok_sim = (sum(hits) / len(hits)) * (len(q_toks) / max(len(q_toks), len(e_toks)))

        sub_bonus = 0.0
        if q_comp and len(q_comp) >= 3 and q_comp in e_comp:
            sub_bonus = 0.80 + 0.12 * (len(q_comp) / float(len(e_comp)))
        else:
            seq = subsequence_score(q_comp, e_comp)
            if seq > 0.0:
                sub_bonus = 0.72 * seq

        single_typo = 0.0
        if dist == 1 and max_len >= 4:
            transp_boost = 0.08 if sorted(q_comp) == sorted(e_comp) else 0.02
            single_typo = min(0.92, dl_sim + transp_boost)

        combined = max(0.55 * dl_sim + 0.28 * dice + 0.17 * tok_sim, single_typo, 0.88 * tok_sim, sub_bonus)
        return min(0.95, combined), "fuzzy"

    def search(self, query: str, limit: int = 20, min_score: float = 0.35) -> list[dict[str, Any]]:
        """The best-scoring artists for a name, as `{name, index, count, score, kind}`; nothing for an empty query."""
        limit = max(1, min(int(limit), 100))
        raw = (query or "").strip()
        if not raw or raw == "@":
            return []

        q_norm = normalize_text(raw)
        q_comp = compact_key(q_norm)
        q_toks = tuple(sorted(t for t in re.split(r"[^a-z0-9]+", q_norm) if t))
        q_tgs = char_trigrams(q_comp)

        cand_votes: dict[int, int] = defaultdict(int)
        if raw.lower() in self.by_exact:
            cand_votes[self.by_exact[raw.lower()]] += 100
        if q_norm in self.by_norm:
            cand_votes[self.by_norm[q_norm]] += 100
        if q_comp in self.by_compact:
            cand_votes[self.by_compact[q_comp]] += 100
        if q_toks in self.by_token_bag:
            cand_votes[self.by_token_bag[q_toks]] += 90
        for alias_k in (q_norm, q_comp):
            for idx in self.by_alias.get(alias_k, ()):
                cand_votes[idx] += 80
        for tg in q_tgs:
            for idx in self.trigrams.get(tg, ()):
                cand_votes[idx] += 1

        if len(self.names) <= 2000 or len(q_comp) <= 2:
            candidates = list(range(len(self.names)))
        else:
            candidates = [i for i, _ in sorted(cand_votes.items(), key=lambda kv: -kv[1])[:250]]

        scored: list[tuple[float, float, str, int]] = []
        for idx in candidates:
            is_alias = idx in self.by_alias.get(q_norm, ()) or idx in self.by_alias.get(q_comp, ())
            if is_alias and q_norm != self._entry_norm[idx]:
                base_score, kind = 0.97, "alias"
            else:
                base_score, kind = self._score_candidate(q_norm, q_comp, q_toks, q_tgs, idx)
            if base_score >= min_score:
                scored.append((base_score + self._pop_bonus(idx), base_score, kind, idx))

        scored.sort(key=lambda item: (-item[0], -self.counts.get(self.names[item[3]], 0), self.names[item[3]]))
        return [
            {
                "name": self.names[idx],
                "index": idx,
                "count": self.counts.get(self.names[idx], 0),
                "score": round(float(base_s), 3),
                "kind": kind,
            }
            for _, base_s, kind, idx in scored[:limit]
        ]

    @staticmethod
    def _split_weight(raw: str, by_exact: dict[str, int]) -> tuple[str, float]:
        name_part = raw.strip()
        weight = 1.0
        if name_part.lstrip("@").strip().lower() not in by_exact:
            m = _OUTER_WEIGHT_RE.match(name_part)
            if m:
                name_part, weight = m.group(1).strip(), float(m.group(2))
            else:
                m2 = _TRAILING_WEIGHT_RE.match(name_part)
                if m2:
                    name_part, weight = m2.group(1).strip(), float(m2.group(2))
        return name_part, weight

    def resolve_one(self, query: str, fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD) -> ResolvedEngram | None:
        """Resolve one explicit name (`by ...`, `@...`, an angle tag's name), with full alias and typo search."""
        raw = (query or "").strip()
        if not raw:
            return None
        name_part, weight = self._split_weight(raw, self.by_exact)
        hits = self.search(name_part, limit=5, min_score=0.35)
        if not hits or hits[0]["score"] < fuzzy_threshold:
            return None
        top = hits[0]
        return ResolvedEngram(
            raw=raw,
            name=top["name"],
            index=int(top["index"]),
            weight=weight,
            score=float(top["score"]),
            match_kind=str(top["kind"]),
        )

    def resolve_bare(self, segment: str, fuzzy_threshold: float = 0.85) -> ResolvedEngram | None:
        """Collision-safe resolution of a plain prompt tag (no `by`/`@`).

        Matches an exact full name, a unique parenthetical handle (`askzy` for `ask (askzy)`), and -- only for long
        multi-letter names -- a close fuzzy match, so a tag such as `smile`, `bow` or `forest` never becomes an artist.
        """
        raw = (segment or "").strip()
        if not raw or len(raw) > 64:
            return None
        name_part, weight = self._split_weight(raw, self.by_exact)
        q_norm = normalize_text(name_part)
        if not q_norm or q_norm in _BARE_COMMON_STOPWORDS:
            return None
        q_comp = compact_key(q_norm)
        if not q_comp or q_comp in _BARE_COMMON_STOPWORDS:
            return None

        if q_norm in self.by_norm:
            idx = self.by_norm[q_norm]
            return ResolvedEngram(raw, self.names[idx], idx, weight, 1.0, "exact")
        if len(q_comp) >= 4 and q_comp in self.by_compact:
            idx = self.by_compact[q_comp]
            return ResolvedEngram(raw, self.names[idx], idx, weight, 1.0, "exact")

        for hk in (q_norm, q_comp):
            cands = self.by_paren_handle.get(hk)
            if cands and len(cands) == 1:
                idx = cands[0]
                return ResolvedEngram(raw, self.names[idx], idx, weight, 0.97, "handle")

        n_words = len(q_norm.split())
        if len(q_comp) >= 8 and n_words <= 5 and "(" not in q_norm:
            q_toks = tuple(sorted(t for t in re.split(r"[^a-z0-9]+", q_norm) if t))
            if q_toks in self.by_token_bag and len(q_toks) >= 2:
                idx = self.by_token_bag[q_toks]
                return ResolvedEngram(raw, self.names[idx], idx, weight, 0.96, "token_swap")
            cand_votes: dict[int, int] = defaultdict(int)
            for tg in char_trigrams(q_comp):
                for idx in self.trigrams.get(tg, ()):
                    cand_votes[idx] += 1
            best_idx = -1
            best_s = 0.0
            for idx, _ in sorted(cand_votes.items(), key=lambda kv: -kv[1])[:40]:
                e_comp = self._entry_compact[idx]
                # Similar length, so `white background` cannot match as a substring.
                if min(len(q_comp), len(e_comp)) / float(max(len(q_comp), len(e_comp), 1)) < 0.72:
                    continue
                max_len = max(len(q_comp), len(e_comp), 1)
                dist = damerau_levenshtein(q_comp, e_comp, max_dist=max(5, max_len // 3))
                dl_sim = max(0.0, 1.0 - dist / float(max_len))
                if dl_sim > best_s:
                    best_s = dl_sim
                    best_idx = idx
            min_bare_sim = 0.78 if (len(q_comp) >= 14 and n_words >= 2) else max(0.84, float(fuzzy_threshold))
            if best_idx >= 0 and best_s >= min_bare_sim:
                return ResolvedEngram(raw, self.names[best_idx], best_idx, weight, round(best_s, 3), "fuzzy")

        return None

    def _resolve_segment(self, seg: str, fuzzy_threshold: float) -> ResolvedEngram | None:
        """The artist one comma- or line-separated prompt segment names, if any."""
        inner_paren = seg[1:].lstrip() if seg.startswith("(") else ""
        is_at = seg.startswith("@") or inner_paren.startswith("@")
        is_by = bool(_BY_PREFIX_RE.match(seg)) or bool(inner_paren and _BY_PREFIX_RE.match(inner_paren))
        if is_at or is_by:
            return self.resolve_one(seg, fuzzy_threshold=fuzzy_threshold)
        return self.resolve_bare(seg, fuzzy_threshold=max(0.84, float(fuzzy_threshold)))

    def tokenize_prompt(
        self, prompt: str, fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD
    ) -> tuple[str, list[ResolvedEngram]]:
        """The prompt without its artist triggers, and the artists they name.

        Artists come in prompt order (angle tags, then `(@..)`, `(by ..)`, then segments), once each (the first
        mention wins), and without a weight of 0: a trigger weighted 0 is removed from the prompt and applies nothing.
        A prompt without a trigger comes back as it is.

        A prompt that is a JSON object, as the layout prompt node builds from canvas regions (alone or inside a Markdown
        code fence, which stays as it is), is read in the string values of its `"caption"` keys only (the summary's and
        the items', at any depth): each is cleaned as plain text, and where that changed it, written back in place as a
        JSON string. Every other byte stays as it was, so keys, the exact `text` of text items and the boxes are never
        read as triggers and the result is valid JSON.
        Artists of several captions come in document order, the first mention winning.
        """
        # A compiled layout may sit in a Markdown code fence, which the layout prompt passes through unchanged.
        stripped = prompt.strip()
        fence = CODE_FENCE.match(stripped)
        start, end = (0, len(prompt))
        if fence is not None:
            start = len(prompt) - len(prompt.lstrip()) + fence.start(1)
            end = start + len(fence.group(1))
        body = prompt[start:end]
        try:
            document = json.loads(body)
        except ValueError:
            document = None
        if isinstance(document, dict):
            cleaned, artists = self._tokenize_layout_captions(body, fuzzy_threshold)
            return prompt[:start] + cleaned + prompt[end:], artists
        return self._tokenize_text(prompt, fuzzy_threshold)

    def _tokenize_layout_captions(self, prompt: str, fuzzy_threshold: float) -> tuple[str, list[ResolvedEngram]]:
        """`tokenize_prompt` for a prompt that is a JSON object: its `"caption"` string values are the text."""
        out: list[str] = []
        copied_to = 0
        found: list[ResolvedEngram] = []
        # Tokens seen before the current one: a string value belongs to the key `"caption"` when `:` and that key
        # directly precede it.
        before: list[str] = []
        for match in _JSON_TOKEN_RE.finditer(prompt):
            token = match.group(0)
            if token[0] == '"' and before[-2:-1] == ['"caption"'] and before[-1] == ":":
                caption = json.loads(token)
                cleaned, artists = self._tokenize_text(caption, fuzzy_threshold)
                if cleaned != caption:
                    out.append(prompt[copied_to : match.start()])
                    out.append(json.dumps(cleaned, ensure_ascii=False))
                    copied_to = match.end()
                    found.extend(artists)
            before.append(token)
            del before[:-2]
        out.append(prompt[copied_to:])
        return "".join(out), self._first_mentions(found)

    @staticmethod
    def _first_mentions(found: list[ResolvedEngram]) -> list[ResolvedEngram]:
        seen: set[int] = set()
        artists: list[ResolvedEngram] = []
        for r in found:
            if r.weight > 0.0 and r.index not in seen:
                seen.add(r.index)
                artists.append(r)
        return artists

    def _tokenize_text(self, prompt: str, fuzzy_threshold: float) -> tuple[str, list[ResolvedEngram]]:
        """`tokenize_prompt` for plain text."""
        if not prompt or not prompt.strip():
            return prompt, []

        found: list[ResolvedEngram] = []
        # Stands for each cut inline span until its segment is judged. A character the prompt does not contain.
        marker = next(chr(c) for c in range(0xE000, 0xF8FF) if chr(c) not in prompt)

        def cut_inline(regex: re.Pattern[str], text: str) -> str:
            def replace(m: re.Match[str]) -> str:
                weight = float(m.group(2)) if m.group(2) else 1.0
                res = self.resolve_one(m.group(1).strip(), fuzzy_threshold=fuzzy_threshold)
                if res is None:
                    return m.group(0)
                found.append(ResolvedEngram(m.group(0), res.name, res.index, weight, res.score, res.match_kind))
                return marker

            return regex.sub(replace, text)

        work = cut_inline(_ANGLE_TAG_RE, prompt)
        work = cut_inline(_WEIGHTED_AT_RE, work)
        work = cut_inline(_WEIGHTED_BY_RE, work)

        # [text, line break that follows it]
        parts = _LINE_BREAK_RE.split(work)
        lines = [[parts[i], parts[i + 1] if i + 1 < len(parts) else ""] for i in range(0, len(parts), 2)]
        removed_any = False
        kept_lines: list[list[str]] = []
        for text, line_break in lines:
            new_text, changed = self._clean_line(text, marker, fuzzy_threshold, found)
            if changed:
                removed_any = True
                if not new_text.strip():
                    # The line held nothing else: it leaves with one of its line breaks.
                    if line_break:
                        continue
                    if kept_lines:
                        kept_lines[-1][1] = ""
                        continue
                    new_text = ""
            kept_lines.append([new_text, line_break])

        if not removed_any:
            return prompt, []

        return "".join(text + line_break for text, line_break in kept_lines), self._first_mentions(found)

    def _clean_line(
        self, line: str, marker: str, fuzzy_threshold: float, found: list[ResolvedEngram]
    ) -> tuple[str, bool]:
        """One line without its artist triggers, and whether anything left it.

        A comma-separated segment that names an artist, or that only held a cut span, goes with its comma. A cut span
        inside a longer segment goes with one adjacent space.
        """
        kept: list[str] = []
        changed = False
        dropped_first = False
        for i, raw_seg in enumerate(line.split(",")):
            seg = raw_seg
            while (at := seg.find(marker)) >= 0:
                end = at
                while end < len(seg) and seg[end] == marker:
                    end += 1
                if end < len(seg) and seg[end] in " \t":
                    end += 1
                elif at > 0 and seg[at - 1] in " \t":
                    at -= 1
                seg = seg[:at] + seg[end:]
            changed = changed or seg != raw_seg
            text = seg.strip()
            res = self._resolve_segment(text, fuzzy_threshold) if text else None
            if res is not None:
                found.append(res)
            if res is not None or (seg != raw_seg and not text):
                changed = True
                dropped_first = dropped_first or i == 0
                continue
            kept.append(seg)
        out = ",".join(kept)
        return (out.lstrip(" \t") if dropped_first else out), changed
