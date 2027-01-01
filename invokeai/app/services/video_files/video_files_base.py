from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, ExitStack, nullcontext
from pathlib import Path
from typing import Collection, Optional, Sequence

from PIL import Image


class VideoFileStorageBase(ABC):
    """Low-level service responsible for storing and retrieving video files."""

    # Stores shared across processes must exclude repairs while a staged delete can still roll back.
    staged_delete_lock: AbstractContextManager[object] = nullcontext()

    @abstractmethod
    def get_path(self, video_name: str, thumbnail: bool = False, video_subfolder: str = "") -> Path:
        """Gets the internal path to a video or its thumbnail."""
        pass

    @abstractmethod
    def save(
        self,
        source_path: Path,
        video_name: str,
        thumbnail_size: int = 256,
        video_subfolder: str = "",
        metadata: Optional[str] = None,
        workflow: Optional[str] = None,
        graph: Optional[str] = None,
        first_frame: Optional[Image.Image] = None,
        move_source: bool = True,
        duration: Optional[float] = None,
        fps: Optional[float] = None,
        *,
        strict_provenance: bool = False,
        upload_journal: object | None = None,
    ) -> None:
        """Saves a video by moving the file at `source_path` into storage, then writes a sibling
        WEBP thumbnail, plus an optional sidecar JSON of metadata/workflow/graph.
        The thumbnail is extracted from a representative frame (the first informative one on a
        seek ladder starting ~1s in; see ``extract_representative_video_frame``), located using
        ``duration``/``fps`` when the caller knows them. A caller that already decoded a
        representative frame can pass it as `first_frame` to skip the extraction.

        `source_path` is **consumed** by default: almost every caller hands over a temp file it just
        wrote, and moving it is both cheaper and the correct lifetime. A caller whose source is a
        file the server still owns — copying an existing video — must pass ``move_source=False``,
        or the copy will take the original's bytes with it.

        `strict_provenance` requires replacing conflicting embedded tags before publishing
        foreign media. Detected private dispatch provenance is protected regardless of
        this flag. A source whose provenance cannot be inspected is not safe to publish.
        Direct uploads supply their guarded ``begin_delete`` token for temporary staging
        and remux files.
        """
        pass

    @abstractmethod
    def get_file_size_bytes(self, video_name: str, video_subfolder: str = "") -> Optional[int]:
        """Bytes the video, its thumbnail and sidecar occupy; None when the video file is missing."""
        pass

    @abstractmethod
    def delete(self, video_name: str, video_subfolder: str = "") -> None:
        """Deletes a video file and its thumbnail (if one exists)."""
        pass

    @abstractmethod
    def stage_delete(self, video_name: str, video_subfolder: str = "") -> object:
        """Moves a video's files out of service and returns a rollback token."""
        pass

    @abstractmethod
    def get_storage_paths(self, name: str, subfolder: str) -> list[Path]:
        """Validated paths for the full file, thumbnail and any sidecar, in that order."""
        pass

    @abstractmethod
    def validate_delete_paths(self, video_name: str, video_subfolder: str = "") -> None:
        """Raises if any file path for the video is invalid."""
        pass

    @abstractmethod
    def begin_delete(self, videos: Sequence[tuple[str, str]], *, upload_guard: ExitStack | None = None) -> object:
        """Durably records a purge intent before video records are removed.
        An upload writer supplies an ExitStack to hold off startup recovery until it finishes.
        """
        pass

    @abstractmethod
    def abandon_delete(self, token: object) -> None:
        """Discards a pending journal after record deletion fails."""
        pass

    @abstractmethod
    def commit_delete(self, token: object, video_names: Optional[Collection[str]] = None) -> None:
        """Permanently removes files represented by a delete token."""
        pass

    @abstractmethod
    def rollback_delete(self, token: object) -> None:
        """Restores files represented by a staged-delete token."""
        pass

    @abstractmethod
    def get_workflow(self, video_name: str, video_subfolder: str = "") -> Optional[str]:
        """Gets the workflow JSON embedded in (or stored beside) a video, if any."""
        pass

    @abstractmethod
    def get_graph(self, video_name: str, video_subfolder: str = "") -> Optional[str]:
        """Gets the graph JSON embedded in (or stored beside) a video, if any."""
        pass

    @abstractmethod
    def validate_path(self, path: str) -> bool:
        """Validates the path given for a video or thumbnail."""
        pass
