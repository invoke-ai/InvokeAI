"""Announcing gallery changes made through the API (`gallery_changed`), so open galleries refresh.

Routes announce after their change is stored. The announcement is best effort: failing to send it never fails the
change, which every client still sees on its next refresh.
"""

import functools
from collections.abc import Callable, Iterable
from typing import Optional, ParamSpec, TypeVar

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import BoardAudience
from invokeai.backend.util.logging import InvokeAILogger

logger = InvokeAILogger.get_logger()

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


def announce_gallery_change(
    current_user: TokenData, board_ids: Iterable[str], previous: Optional[BoardAudience] = None
) -> None:
    """Tell those who can see each board, and those in `previous` (who could see the changed board before the change),
    that it changed. One announcement per board, each to that board's own audience, so a change spanning a private and
    a public board never shows the private one's id to everyone."""
    try:
        events = ApiDependencies.invoker.services.events
        for board_id in dict.fromkeys(board_ids):
            audience = board_audience([board_id])
            if previous is not None and board_id != "none":
                audience = BoardAudience(
                    everyone=audience.everyone or previous.everyone,
                    user_ids=tuple(dict.fromkeys((*previous.user_ids, *audience.user_ids))),
                )
            events.emit_gallery_changed(current_user.user_id, [board_id], audience.everyone, audience.user_ids)
    except Exception:
        logger.exception("Could not announce a gallery change")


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
