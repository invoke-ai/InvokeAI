"""Announcing gallery changes made through the API (`gallery_changed`), so open galleries refresh.

Routes announce after their change is stored. The announcement is best effort: failing to send it never fails the
change, which every client still sees on its next refresh.
"""

import functools
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Optional, ParamSpec, TypeVar

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import BoardAudience
from invokeai.backend.util.logging import InvokeAILogger

logger = InvokeAILogger.get_logger()

# A deletion's names are split over events of at most this many of each kind: a board can hold any number.
MAX_DELETED_NAMES_PER_EVENT = 1000

P = ParamSpec("P")
R = TypeVar("R")


def board_audience(board_ids: Iterable[str]) -> BoardAudience:
    """Who may see any of the boards now. "none" and boards that no longer exist add no one."""
    everyone = False
    user_ids: dict[str, None] = {}
    for board_id in board_ids:
        if board_id == "none":
            continue
        audience = ApiDependencies.invoker.services.board_access.audience(board_id)
        if audience is None:
            continue
        everyone = everyone or audience.everyone
        user_ids.update(dict.fromkeys(audience.user_ids))
    return BoardAudience(everyone=everyone, user_ids=tuple(user_ids))


def audience_before_change(board_ids: Iterable[str]) -> Optional[BoardAudience]:
    """`board_audience`, for a route to read before a change that can hide or delete a board; None when it cannot be
    read, so the change still goes ahead."""
    try:
        return board_audience(board_ids)
    except Exception:
        logger.exception("Could not tell who sees a board before changing it")
        return None


@dataclass(frozen=True)
class MediaViewers:
    """Who could see an image or a video: its board's audience, and its owner, who may always see it."""

    board_id: str
    owner_id: Optional[str]
    audience: BoardAudience


def _viewers(
    names: Iterable[str], lookups: Callable[[], tuple[Callable[[str], Optional[str]], Callable[[str], Optional[str]]]]
) -> dict[str, MediaViewers]:
    audiences: dict[str, BoardAudience] = {}
    viewers: dict[str, MediaViewers] = {}
    try:
        owner_of, board_of = lookups()
    except Exception:
        logger.exception("Could not tell who sees media before deleting it")
        return viewers
    for name in names:
        try:
            board_id = board_of(name) or "none"
            if board_id not in audiences:
                audiences[board_id] = board_audience([board_id])
            viewers[name] = MediaViewers(board_id, owner_of(name), audiences[board_id])
        except Exception:
            logger.exception("Could not tell who sees %s before deleting it", name)
    return viewers


def image_viewers(image_names: Iterable[str]) -> dict[str, MediaViewers]:
    """Who sees each image, for a route to read before deleting them. Images it cannot be read for are left out, so
    their deletion still goes ahead, announced without their names."""

    def lookups():
        services = ApiDependencies.invoker.services
        return services.image_records.get_user_id, services.board_image_records.get_board_for_image

    return _viewers(image_names, lookups)


def video_viewers(video_names: Iterable[str]) -> dict[str, MediaViewers]:
    """`image_viewers`, for videos."""

    def lookups():
        services = ApiDependencies.invoker.services
        return services.video_records.get_user_id, services.board_video_records.get_board_for_video

    return _viewers(video_names, lookups)


def announce_gallery_change(
    current_user: TokenData,
    board_ids: Iterable[str],
    previous: Optional[BoardAudience] = None,
    *,
    deleted_images: Optional[Mapping[str, MediaViewers]] = None,
    deleted_videos: Optional[Mapping[str, MediaViewers]] = None,
    deleted_board_id: Optional[str] = None,
) -> None:
    """Tell those who can see each board, and those in `previous` (who could see the changed board before the change),
    that it changed. One announcement per board, each to that board's own audience, so a change spanning a private and
    a public board never shows the private one's id to everyone. `deleted_images` and `deleted_videos` say who could
    see each item deleted for good: only they are told its name, whatever became of the board since."""
    try:
        images = deleted_images or {}
        videos = deleted_videos or {}
        boards_of_deleted = (viewers.board_id for viewers in (*images.values(), *videos.values()))
        for board_id in dict.fromkeys((*board_ids, *boards_of_deleted)):
            board_images = {name: viewers for name, viewers in images.items() if viewers.board_id == board_id}
            board_videos = {name: viewers for name, viewers in videos.items() if viewers.board_id == board_id}
            deleted = (*board_images.values(), *board_videos.values())
            if deleted:
                audience = deleted[0].audience
            else:
                audience = board_audience([board_id])
                if previous is not None and board_id != "none":
                    audience = BoardAudience(
                        everyone=audience.everyone or previous.everyone,
                        user_ids=tuple(dict.fromkeys((*previous.user_ids, *audience.user_ids))),
                    )
            board_deleted = board_id == deleted_board_id
            _emit(current_user, board_id, audience, board_deleted, list(board_images), list(board_videos))
            if audience.everyone:
                continue
            # Items on no board, or on one their owner lost access to: each owner is told of their own alone.
            owners = dict.fromkeys(viewers.owner_id for viewers in deleted)
            for owner_id in owners:
                if owner_id is None or owner_id == current_user.user_id or owner_id in audience.user_ids:
                    continue
                _emit(
                    current_user,
                    board_id,
                    BoardAudience(everyone=False, user_ids=(owner_id,)),
                    board_deleted,
                    [name for name, viewers in board_images.items() if viewers.owner_id == owner_id],
                    [name for name, viewers in board_videos.items() if viewers.owner_id == owner_id],
                )
    except Exception:
        logger.exception("Could not announce a gallery change")


def _emit(
    current_user: TokenData,
    board_id: str,
    audience: BoardAudience,
    board_deleted: bool,
    images: list[str],
    videos: list[str],
) -> None:
    for start in range(0, max(len(images), len(videos), 1), MAX_DELETED_NAMES_PER_EVENT):
        end = start + MAX_DELETED_NAMES_PER_EVENT
        ApiDependencies.invoker.services.events.emit_gallery_changed(
            current_user.user_id,
            [board_id],
            audience.everyone,
            audience.user_ids,
            board_deleted=board_deleted,
            deleted_image_names=images[start:end],
            deleted_video_names=videos[start:end],
        )


def announces_gallery_change(route: Callable[P, R]) -> Callable[P, R]:
    """Announce the boards a route's result names in `affected_boards`, once the route has made its change."""

    @functools.wraps(route)
    def announcing(*args: P.args, **kwargs: P.kwargs) -> R:
        result = route(*args, **kwargs)
        current_user = kwargs.get("current_user")
        if isinstance(current_user, TokenData):
            announce_gallery_change(current_user, getattr(result, "affected_boards", None) or [])
        return result

    return announcing
