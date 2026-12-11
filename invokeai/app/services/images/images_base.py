from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Callable, Optional

from PIL.Image import Image as PILImageType

from invokeai.app.invocations.fields import MetadataField
from invokeai.app.services.image_records.image_records_common import (
    ImageCategory,
    ImageNamesResult,
    ImageRecord,
    ImageRecordChanges,
    ResourceOrigin,
)
from invokeai.app.services.images.images_common import ImageDTO
from invokeai.app.services.shared.intermediate_delete import IntermediateDeleteGuard, IntermediateDeleteResult
from invokeai.app.services.shared.media_batch import MediaBatchOutcome
from invokeai.app.services.shared.pagination import OffsetPaginatedResults, SQLiteDirection


class ImageServiceABC(ABC):
    """High-level service for image management."""

    _on_changed_callbacks: list[Callable[[ImageDTO], None]]
    _on_deleted_callbacks: list[Callable[[str], None]]

    def __init__(self) -> None:
        self._on_changed_callbacks = []
        self._on_deleted_callbacks = []

    def on_changed(self, on_changed: Callable[[ImageDTO], None]) -> None:
        """Register a callback for when an image is changed"""
        self._on_changed_callbacks.append(on_changed)

    def on_deleted(self, on_deleted: Callable[[str], None]) -> None:
        """Register a callback for when an image is deleted"""
        self._on_deleted_callbacks.append(on_deleted)

    def _on_changed(self, item: ImageDTO) -> None:
        for callback in self._on_changed_callbacks:
            callback(item)

    def notify_deleted(self, image_name: str) -> None:
        """Notify registered listeners after an image record has been deleted."""
        for callback in self._on_deleted_callbacks:
            callback(image_name)

    @abstractmethod
    def create(
        self,
        image: PILImageType,
        image_origin: ResourceOrigin,
        image_category: ImageCategory,
        node_id: Optional[str] = None,
        session_id: Optional[str] = None,
        board_id: Optional[str] = None,
        is_intermediate: Optional[bool] = False,
        metadata: Optional[str] = None,
        workflow: Optional[str] = None,
        graph: Optional[str] = None,
        user_id: Optional[str] = None,
        project_id: Optional[str] = None,
        resolved_inputs: Optional[str] = None,
        created_at: Optional[datetime] = None,
    ) -> ImageDTO:
        """Creates an image, storing its metadata and optional per-image resolved-input Graph JSON."""
        pass

    @abstractmethod
    def copy(
        self,
        source_image_name: str,
        board_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> ImageDTO:
        """Duplicates an existing image under a new identity, optionally onto a board.

        The record is cloned and the file copied byte for byte — no decode, no re-encode — so
        embedded metadata, workflow and graph travel with it. The copy is never intermediate and
        is never starred.
        """
        pass

    @abstractmethod
    def update(
        self,
        image_name: str,
        changes: ImageRecordChanges,
    ) -> ImageDTO:
        """Updates an image."""
        pass

    @abstractmethod
    def set_starred(self, image_names: list[str], starred: bool) -> MediaBatchOutcome:
        """Stars or unstars each image through `update`, classifying every name (see `media_batch`)."""
        pass

    @abstractmethod
    def get_pil_image(self, image_name: str) -> PILImageType:
        """Gets an image as a PIL image."""
        pass

    @abstractmethod
    def get_bytes(self, image_name: str, thumbnail: bool = False) -> bytes:
        """Gets the raw bytes of an image or its thumbnail."""
        pass

    @abstractmethod
    def get_local_path(self, image_name: str, thumbnail: bool = False) -> Optional[Path]:
        """Gets a real local filesystem path for the image, or None if the backend has none (e.g. S3)."""
        pass

    @abstractmethod
    def open_stream(self, image_name: str, thumbnail: bool = False) -> BinaryIO:
        """Opens a readable binary stream of the image's bytes. The caller is responsible for closing it."""
        pass

    @abstractmethod
    def get_content_length(self, image_name: str, thumbnail: bool = False) -> Optional[int]:
        """Gets the byte length of an image or thumbnail when cheaply available."""
        pass

    @abstractmethod
    def get_record(self, image_name: str) -> ImageRecord:
        """Gets an image record."""
        pass

    @abstractmethod
    def get_dto(self, image_name: str) -> ImageDTO:
        """Gets an image DTO."""
        pass

    @abstractmethod
    def get_metadata(self, image_name: str) -> Optional[MetadataField]:
        """Gets an image's metadata."""
        pass

    @abstractmethod
    def get_workflow(self, image_name: str) -> Optional[str]:
        """Gets an image's workflow."""
        pass

    @abstractmethod
    def get_graph(self, image_name: str) -> Optional[str]:
        """Gets an image's workflow."""
        pass

    @abstractmethod
    def get_resolved_inputs(self, image_name: str) -> Optional[str]:
        """Gets an image's resolved-input Graph JSON, when present."""
        pass

    @abstractmethod
    def get_path(self, image_name: str, thumbnail: bool = False) -> str:
        """Gets an image's path."""
        pass

    @abstractmethod
    def get_served_path(self, image_name: str, thumbnail: bool = False) -> str:
        """Gets the path of an image or thumbnail to serve.

        Raises `ImageRecordNotFoundException` when there is no record and `ImageFileNotFoundException` when the
        record exists but its original file does not (the thumbnail alone cannot stand in for it), and
        `ImageStorageUnavailableException` when the storage folder itself is missing.
        """
        pass

    @abstractmethod
    def validate_path(self, path: str) -> bool:
        """Validates an image's path."""
        pass

    @abstractmethod
    def get_url(self, image_name: str, thumbnail: bool = False) -> str:
        """Gets an image's or thumbnail's URL."""
        pass

    @abstractmethod
    def get_many(
        self,
        offset: int = 0,
        limit: int = 10,
        starred_first: bool = True,
        order_dir: SQLiteDirection = SQLiteDirection.Descending,
        image_origin: Optional[ResourceOrigin] = None,
        categories: Optional[list[ImageCategory]] = None,
        is_intermediate: Optional[bool] = None,
        board_id: Optional[str] = None,
        search_term: Optional[str] = None,
        created_from: Optional[str] = None,
        created_to: Optional[str] = None,
        user_id: Optional[str] = None,
        is_admin: bool = False,
    ) -> OffsetPaginatedResults[ImageDTO]:
        """Gets a paginated list of image DTOs with starred images first when starred_first=True.

        created_from/created_to are inclusive YYYY-MM-DD bounds on created_at (UTC days).
        """
        pass

    @abstractmethod
    def delete(self, image_name: str):
        """Deletes an image."""
        pass

    @abstractmethod
    def delete_intermediates_by_names(
        self, image_names: list[str], guard: Optional[IntermediateDeleteGuard] = None
    ) -> IntermediateDeleteResult:
        """Deletes the named images that are still intermediates, journalled, reporting the names removed.

        ``guard`` is consulted on the deleting transaction so the cleanup policy's final check and
        the record removal are one atomic step.
        """
        pass

    @abstractmethod
    def delete_many(self, image_names: list[str]) -> MediaBatchOutcome:
        """Deletes these images' records and files in journaled units, classifying every name (see `media_batch`)."""
        pass

    @abstractmethod
    def get_image_names(
        self,
        starred_first: bool = True,
        order_dir: SQLiteDirection = SQLiteDirection.Descending,
        image_origin: Optional[ResourceOrigin] = None,
        categories: Optional[list[ImageCategory]] = None,
        is_intermediate: Optional[bool] = None,
        board_id: Optional[str] = None,
        search_term: Optional[str] = None,
        created_from: Optional[str] = None,
        created_to: Optional[str] = None,
        user_id: Optional[str] = None,
        is_admin: bool = False,
    ) -> ImageNamesResult:
        """Gets ordered list of image names with metadata for optimistic updates.

        created_from/created_to are inclusive YYYY-MM-DD bounds on created_at (UTC days).
        """
        pass
