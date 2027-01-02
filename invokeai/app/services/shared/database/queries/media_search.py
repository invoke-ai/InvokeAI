"""Literal search over a media record's JSON metadata and plain timestamp."""

import json
from typing import NamedTuple, Optional

from sqlalchemy import or_
from sqlalchemy.sql.elements import ColumnElement

from invokeai.app.services.shared.database.dialect import CaseInsensitiveLike, like_contains


class MediaSearch(NamedTuple):
    """The statement shape for a media search, expressed in GLOB counts (0 means LIKE)."""

    raw_globs: int
    json_globs: Optional[int]

    def condition(self, metadata: ColumnElement[str], created_at: ColumnElement[str]) -> ColumnElement[bool]:
        conditions = [
            CaseInsensitiveLike(metadata, "pattern", self.raw_globs),
            CaseInsensitiveLike(created_at, "pattern", self.raw_globs),
        ]
        if self.json_globs is not None:
            conditions.append(CaseInsensitiveLike(metadata, "json_pattern", self.json_globs))
        return or_(*conditions)


def media_search(term: Optional[str], dialect_name: str) -> tuple[Optional[MediaSearch], dict[str, Optional[str]]]:
    if not term:
        return None, {}
    raw = like_contains(term, dialect_name)
    parameters = raw.bind("pattern", raw.globs)
    # MetadataField.model_dump_json() keeps Unicode intact. Retain the raw match for JSON snippets.
    escaped = json.dumps(term, ensure_ascii=False)[1:-1]
    if escaped == term:
        return MediaSearch(raw.globs, None), parameters
    encoded = like_contains(escaped, dialect_name)
    return MediaSearch(raw.globs, encoded.globs), {**parameters, **encoded.bind("json_pattern", encoded.globs)}
