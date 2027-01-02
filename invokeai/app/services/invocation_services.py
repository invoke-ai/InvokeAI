from __future__ import annotations

from typing import TYPE_CHECKING

from invokeai.app.services.board_access.board_access_default import BoardAccessService
from invokeai.app.services.object_serializer.object_serializer_base import ObjectSerializerBase
from invokeai.app.services.style_preset_images.style_preset_images_base import StylePresetImageFileStorageBase
from invokeai.app.services.style_preset_records.style_preset_records_base import StylePresetRecordsStorageBase
from invokeai.app.services.system_prompt_records.system_prompt_records_base import SystemPromptRecordsStorageBase
from invokeai.app.services.wildcard_records.wildcard_records_base import WildcardRecordsStorageBase
from invokeai.app.services.worker_tokens.worker_tokens_default import WorkerTokensService

if TYPE_CHECKING:
    from logging import Logger

    import torch

    from invokeai.app.services.board_image_records.board_image_records_base import BoardImageRecordStorageBase
    from invokeai.app.services.board_images.board_images_base import BoardImagesServiceABC
    from invokeai.app.services.board_records.board_records_base import BoardRecordStorageBase
    from invokeai.app.services.board_video_records.board_video_records_base import BoardVideoRecordStorageBase
    from invokeai.app.services.boards.boards_base import BoardServiceABC
    from invokeai.app.services.bulk_download.bulk_download_base import BulkDownloadBase
    from invokeai.app.services.client_state_persistence.client_state_persistence_base import ClientStatePersistenceABC
    from invokeai.app.services.config import InvokeAIAppConfig
    from invokeai.app.services.download import DownloadQueueServiceBase
    from invokeai.app.services.events.events_base import EventServiceBase
    from invokeai.app.services.external_generation.external_generation_base import ExternalGenerationServiceBase
    from invokeai.app.services.files.files_base import FileServiceBase
    from invokeai.app.services.fonts.fonts_default import FontService
    from invokeai.app.services.gallery.gallery_base import GalleryServiceABC
    from invokeai.app.services.gallery_maintenance.gallery_maintenance_default import GalleryMaintenanceService
    from invokeai.app.services.image_files.image_files_base import ImageFileStorageBase
    from invokeai.app.services.image_index.image_index_base import ImageIndexServiceBase
    from invokeai.app.services.image_index.image_index_records_base import ImageIndexRecordsBase
    from invokeai.app.services.image_moves.image_moves_default import ImageMoveService
    from invokeai.app.services.image_records.image_records_base import ImageRecordStorageBase
    from invokeai.app.services.images.images_base import ImageServiceABC
    from invokeai.app.services.intermediates.intermediates_base import IntermediatesServiceBase
    from invokeai.app.services.invocation_cache.invocation_cache_base import InvocationCacheBase
    from invokeai.app.services.invocation_stats.invocation_stats_base import InvocationStatsServiceBase
    from invokeai.app.services.model_images.model_images_base import ModelImageFileStorageBase
    from invokeai.app.services.model_manager.model_manager_base import ModelManagerServiceBase
    from invokeai.app.services.model_relationship_records.model_relationship_records_base import (
        ModelRelationshipRecordStorageBase,
    )
    from invokeai.app.services.model_relationships.model_relationships_base import ModelRelationshipsServiceABC
    from invokeai.app.services.names.names_base import NameServiceBase
    from invokeai.app.services.progress_previews.progress_previews_base import ProgressPreviewsBase
    from invokeai.app.services.project_records.project_records_base import ProjectRecordsStorageBase
    from invokeai.app.services.session_processor.session_processor_base import SessionProcessorBase
    from invokeai.app.services.session_queue.session_queue_base import SessionQueueBase
    from invokeai.app.services.shared.database.database import Database
    from invokeai.app.services.urls.urls_base import UrlServiceBase
    from invokeai.app.services.users.users_base import UserServiceBase
    from invokeai.app.services.video_files.video_files_base import VideoFileStorageBase
    from invokeai.app.services.video_records.video_records_base import VideoRecordStorageBase
    from invokeai.app.services.videos.videos_base import VideoServiceABC
    from invokeai.app.services.workflow_records.workflow_records_base import WorkflowRecordsStorageBase
    from invokeai.app.services.workflow_thumbnails.workflow_thumbnails_base import WorkflowThumbnailServiceBase
    from invokeai.app.services.working_memory_calibration.working_memory_calibration_base import (
        WorkingMemoryCalibrationServiceBase,
    )
    from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData


def _default_progress_previews() -> "ProgressPreviewsBase":
    from invokeai.app.services.progress_previews.progress_previews_default import MemoryProgressPreviews

    return MemoryProgressPreviews()


class InvocationServices:
    """Services that can be used by invocations"""

    def __init__(
        self,
        board_images: "BoardImagesServiceABC",
        board_image_records: "BoardImageRecordStorageBase",
        boards: "BoardServiceABC",
        board_records: "BoardRecordStorageBase",
        bulk_download: "BulkDownloadBase",
        configuration: "InvokeAIAppConfig",
        database: "Database",
        events: "EventServiceBase",
        images: "ImageServiceABC",
        image_files: "ImageFileStorageBase",
        image_records: "ImageRecordStorageBase",
        logger: "Logger",
        model_images: "ModelImageFileStorageBase",
        model_manager: "ModelManagerServiceBase",
        model_relationships: "ModelRelationshipsServiceABC",
        model_relationship_records: "ModelRelationshipRecordStorageBase",
        download_queue: "DownloadQueueServiceBase",
        external_generation: "ExternalGenerationServiceBase",
        performance_statistics: "InvocationStatsServiceBase",
        session_queue: "SessionQueueBase",
        session_processor: "SessionProcessorBase",
        invocation_cache: "InvocationCacheBase",
        names: "NameServiceBase",
        urls: "UrlServiceBase",
        workflow_records: "WorkflowRecordsStorageBase",
        tensors: "ObjectSerializerBase[torch.Tensor]",
        conditioning: "ObjectSerializerBase[ConditioningFieldData]",
        style_preset_records: "StylePresetRecordsStorageBase",
        wildcard_records: "WildcardRecordsStorageBase",
        style_preset_image_files: "StylePresetImageFileStorageBase",
        system_prompt_records: "SystemPromptRecordsStorageBase",
        workflow_thumbnails: "WorkflowThumbnailServiceBase",
        client_state_persistence: "ClientStatePersistenceABC",
        project_records: "ProjectRecordsStorageBase",
        users: "UserServiceBase",
        videos: "VideoServiceABC",
        video_files: "VideoFileStorageBase",
        video_records: "VideoRecordStorageBase",
        board_video_records: "BoardVideoRecordStorageBase",
        gallery: "GalleryServiceABC",
        image_index_records: "ImageIndexRecordsBase",
        image_index: "ImageIndexServiceBase",
        intermediates: "IntermediatesServiceBase",
        image_moves: "ImageMoveService | None" = None,
        files: "FileServiceBase | None" = None,
        progress_previews: "ProgressPreviewsBase | None" = None,
        fonts: "FontService | None" = None,
        gallery_maintenance: "GalleryMaintenanceService | None" = None,
        working_memory_calibration: "WorkingMemoryCalibrationServiceBase | None" = None,
        board_access: "BoardAccessService | None" = None,
        worker_tokens: "WorkerTokensService | None" = None,
    ):
        self.board_images = board_images
        self.board_image_records = board_image_records
        self.boards = boards
        self.board_records = board_records
        self.bulk_download = bulk_download
        self.configuration = configuration
        self.database = database
        self.events = events
        self.images = images
        self.image_files = image_files
        self.image_records = image_records
        self.logger = logger
        self.model_images = model_images
        self.model_manager = model_manager
        self.model_relationships = model_relationships
        self.model_relationship_records = model_relationship_records
        self.download_queue = download_queue
        self.external_generation = external_generation
        self.performance_statistics = performance_statistics
        self.session_queue = session_queue
        self.image_moves = image_moves
        # Pure in-memory state with no dependencies, so callers (including the many test
        # constructors) may leave it out.
        self.progress_previews: "ProgressPreviewsBase" = (
            progress_previews if progress_previews is not None else _default_progress_previews()
        )
        self.session_processor = session_processor
        self.invocation_cache = invocation_cache
        self.names = names
        self.urls = urls
        self.workflow_records = workflow_records
        self.tensors = tensors
        self.conditioning = conditioning
        self.style_preset_records = style_preset_records
        self.wildcard_records = wildcard_records
        self.style_preset_image_files = style_preset_image_files
        self.system_prompt_records = system_prompt_records
        self.workflow_thumbnails = workflow_thumbnails
        self.client_state_persistence = client_state_persistence
        self.project_records = project_records
        self.users = users
        self.files = files
        self.videos = videos
        self.video_files = video_files
        self.video_records = video_records
        self.board_video_records = board_video_records
        self.gallery = gallery
        self.image_index_records = image_index_records
        self.image_index = image_index
        self.fonts = fonts
        self.intermediates = intermediates
        self.gallery_maintenance = gallery_maintenance
        self.working_memory_calibration = working_memory_calibration
        # Stateless over the database, so a real one is the default: no caller should get looser rules by leaving it
        # out.
        self.board_access = board_access or BoardAccessService(database)
        # Nothing but the database behind it, so a real one is the default.
        self.worker_tokens = worker_tokens or WorkerTokensService(database)
