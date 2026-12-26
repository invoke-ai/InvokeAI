from abc import ABC, abstractmethod
from typing import Optional

from invokeai.app.services.image_records.image_records_common import ImageCategory


class BoardVideoRecordStorageBase(ABC):
    """Abstract base class for the one-to-many board-video relationship record storage."""

    @abstractmethod
    def add_video_to_board(self, board_id: str, video_name: str) -> None:
        """Adds a video to a board."""
        pass

    @abstractmethod
    def remove_video_from_board(self, video_name: str, board_id: str) -> bool:
        """Removes a video from this board. False means it was not on it, and nothing was changed.

        Scoped to the board so that a caller authorized against it cannot take the video off another board it
        was moved to in the meantime.
        """
        pass

    @abstractmethod
    def get_all_board_video_names_for_board(
        self,
        board_id: str,
        categories: list[ImageCategory] | None,
        is_intermediate: bool | None,
        user_id: Optional[str] = None,
    ) -> list[str]:
        """Gets all board videos for a board, as a list of the video names.

        When ``user_id`` is provided, results are restricted to videos owned by that user;
        pass ``None`` for the admin path (no per-user restriction).
        """
        pass

    @abstractmethod
    def get_board_for_video(self, video_name: str) -> Optional[str]:
        """Gets a video's board id, if it has one."""
        pass

    @abstractmethod
    def get_counts_for_board(self, board_id: str) -> tuple[int, int]:
        """Gets the numbers of videos and of asset-category (non-'general') videos on a board, intermediates not
        counted."""
        pass
