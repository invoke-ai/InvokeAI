from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from invokeai.app.services.board_access.board_access_common import BoardAction, BoardRole, MemberRole
from invokeai.app.services.board_records.board_records_common import (
    VISIBILITY_BY_GENERAL_ACCESS,
    BoardRecord,
    BoardVisibility,
)
from invokeai.app.services.users.users_common import UserRef


class BoardDTO(BoardRecord):
    """Deserialized board record with cover image URL and image count."""

    cover_image_name: Optional[str] = Field(description="The name of the board's cover image.")
    """The URL of the thumbnail of the most recent image in the board."""
    cover_video_name: Optional[str] = Field(
        default=None, description="The name of the board's cover video, when the most recent item is a video."
    )
    """The name of the cover video, set when the most-recent item on the board is a video rather than an image."""
    image_count: int = Field(description="The number of images in the board.")
    """The number of images in the board."""
    video_count: int = Field(
        default=0, description="The number of videos in the board that the gallery's Media or Uploads view lists."
    )
    """Generated ('general') and asset videos together. Like images, a video of a category neither view lists is
    not counted."""
    asset_count: int = Field(description="The number of assets in the board.")
    """The number of assets in the board."""
    asset_video_count: int = Field(
        default=0, description="The number of asset-category videos in the board, which the Uploads view lists."
    )
    """Uploaded videos are assets ('user' category) while generated videos are 'general', mirroring images. Part of
    `video_count`; it lets clients split that count across the Media and Uploads views."""
    owner_username: Optional[str] = Field(
        default=None,
        description=(
            "The board owner's display name. Admins get the email of an owner without one; other callers get"
            " 'Unknown user'. Null when the owner's account no longer exists."
        ),
    )
    board_visibility: BoardVisibility = Field(
        default=BoardVisibility.Private,
        description="Deprecated, to be removed in 8.0: `general_access` under its old name.",
        json_schema_extra={"deprecated": True},
    )
    my_role: Optional[BoardRole] = Field(
        default=None, description="The caller's own role on the board; null when only admin rights give access."
    )
    allowed_actions: list[BoardAction] = Field(
        default_factory=list, description="The board actions the caller may take. Gate interfaces on these."
    )
    admin_override: bool = Field(
        default=False, description="Whether admin rights give the caller more than `my_role` does."
    )
    is_inbox: bool = Field(
        default=False, description="Whether this board is its project's inbox, which only the project APIs may change."
    )
    """The inbox is the one board every project has: it takes the project's name, cannot be moved,
    renamed, archived or deleted through the generic board routes, and goes with the project when
    the project is deleted. Derived by joining `projects.board_id`, never stored on `boards`; the
    board's membership (`project_id`) is the stored fact, and an inbox is always a member of its
    own project."""


class BoardMemberDTO(BaseModel):
    """An account a board is shared with."""

    user: UserRef = Field(description="The member")
    role: MemberRole = Field(description="The member's role on the board")
    granted_at: datetime = Field(description="When the account was added, or its role last changed")
    granted_by: Optional[UserRef] = Field(description="Who last granted the role; null once that account is deleted")


class BoardMembersDTO(BaseModel):
    """Who a board belongs to and who it is shared with."""

    owner: Optional[UserRef] = Field(description="The board's owner; null when the account no longer exists")
    members: list[BoardMemberDTO] = Field(description="The accounts the board is shared with, earliest grant first")


def board_record_to_dto(
    board_record: BoardRecord,
    cover_image_name: Optional[str],
    image_count: int,
    asset_count: int,
    owner_username: Optional[str] = None,
    cover_video_name: Optional[str] = None,
    video_count: int = 0,
    asset_video_count: int = 0,
    is_inbox: bool = False,
) -> BoardDTO:
    """Converts a board record to a board DTO, describing it to no one in particular: `BoardService` adds what
    depends on the caller."""
    return BoardDTO(
        **board_record.model_dump(exclude={"cover_image_name"}),
        board_visibility=VISIBILITY_BY_GENERAL_ACCESS[board_record.general_access],
        cover_image_name=cover_image_name,
        cover_video_name=cover_video_name,
        image_count=image_count,
        video_count=video_count,
        asset_count=asset_count,
        asset_video_count=asset_video_count,
        owner_username=owner_username,
        is_inbox=is_inbox,
    )
