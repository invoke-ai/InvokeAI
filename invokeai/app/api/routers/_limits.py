"""Request-size limits shared by more than one router.

These are ceilings on what a single request may ask the server to do, as opposed to what a caller
is allowed to do (`_access.py`) or how a listing is paged (`shared/pagination.py`).
"""

from datetime import datetime
from typing import Optional

from fastapi import HTTPException

from invokeai.app.services.shared.database.types import backdated_moment

# Copying media is per-item work the server performs synchronously — a record insert and a file
# copy each — so one request's cost is unbounded without a cap. The frontend's largest batch is a
# project board being duplicated, which its own archive limits already keep well under this.
MAX_COPY_BATCH_SIZE = 1000

# Every name in a batch body costs at least one DB lookup, so an unbounded list lets an
# authenticated client pin a worker with a single request.
#
# "At least one" is doing real work in that sentence. The authorization helpers in _access.py
# short-circuit for an admin (no query) and a direct owner (one), but a user acting on someone
# else's item on a board they share costs three indexed reads per name: the item's owner, its
# board, and that board's access facts. That is the case the bound has to hold, and it is why no
# route gets a laxer one: the oversized selections this cap rejects are split client-side instead.
MAX_IMAGE_BATCH_SIZE = 1000
MAX_VIDEO_BATCH_SIZE = 1000


def validate_upload_created_at(created_at: Optional[datetime], is_intermediate: bool) -> None:
    """Refuses a stated creation time the server could not store, or one that has no purpose on an intermediate.

    An intermediate is cleaned up by age, so a backdated one would skip the grace window it is owed; the time exists
    to keep a gallery's order, and an intermediate is in no gallery.
    """
    if created_at is None:
        return
    if is_intermediate:
        raise HTTPException(status_code=422, detail="created_at cannot be set on an intermediate upload")
    try:
        backdated_moment(created_at)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"created_at: {error}") from error
