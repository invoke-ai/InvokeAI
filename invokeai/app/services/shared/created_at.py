"""The creation time a caller states for media it creates, and the rules it must meet.

The media services own these rules; the record stores take the moment they return and store it as given.
"""

from datetime import datetime, timezone
from typing import Optional

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class InvalidCreatedAtError(ValueError):
    """The stated creation time is one the server refuses to record."""


def resolve_created_at(created_at: Optional[datetime], is_intermediate: Optional[bool]) -> Optional[datetime]:
    """The UTC moment a record is stored under for a stated creation time, or None to create it now.

    A time without a zone is UTC. One in the future is clamped to now: media cannot pin itself above everything
    created after it by claiming a later time. One before 1970, or one a zone offset carries out of the
    representable years, is refused. So is a time on an intermediate: intermediates are cleaned up by age, so a
    backdated one would skip the grace window it is owed, and the time exists to keep a gallery's order, which an
    intermediate is not in.
    """
    if created_at is None:
        return None
    if is_intermediate:
        raise InvalidCreatedAtError("created_at cannot be set on an intermediate")
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    try:
        created_at = created_at.astimezone(timezone.utc)
    except OverflowError as error:
        raise InvalidCreatedAtError("created_at is out of range") from error
    if created_at < _EPOCH:
        raise InvalidCreatedAtError("created_at is before 1970")
    return min(created_at, datetime.now(timezone.utc))


def source_created_at(created_at: str | datetime) -> Optional[datetime]:
    """The moment a copy of an existing record is stored under: the source's own creation time.

    A source whose time the rules refuse (a row imported with a file's modification time from before 1970, say) gives
    None, so its copy is created now rather than failing.
    """
    try:
        moment = created_at if isinstance(created_at, datetime) else datetime.fromisoformat(created_at)
        return resolve_created_at(moment, False)
    except ValueError:
        return None
