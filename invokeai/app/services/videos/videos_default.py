from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Optional

from PIL import Image

from invokeai.app.invocations.fields import MetadataField
from invokeai.app.services.image_records.image_records_common import (
    ImageCategory,
    InvalidImageCategoryException,
    InvalidOriginException,
    ResourceOrigin,
)
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.created_at import resolve_created_at, source_created_at
from invokeai.app.services.shared.database.queries.uploads import UploadRequest
from invokeai.app.services.shared.intermediate_delete import (
    IntermediateDeleteGuard,
    IntermediateDeleteResult,
    JournaledDeleteAdapter,
    delete_journaled_intermediates,
)
from invokeai.app.services.shared.media_batch import (
    BatchDeleteAdapter,
    MediaBatchOutcome,
    delete_by_names,
    update_by_names,
)
from invokeai.app.services.shared.media_uploads import save_media_files
from invokeai.app.services.shared.pagination import OffsetPaginatedResults, SQLiteDirection
from invokeai.app.services.video_files.video_files_common import (
    VideoFileDeleteException,
    VideoFileNotFoundException,
    VideoFileSaveException,
)
from invokeai.app.services.video_records.video_records_common import (
    VideoNamesResult,
    VideoRecord,
    VideoRecordChanges,
    VideoRecordNotFoundException,
    VideoRecordSaveException,
)
from invokeai.app.services.videos.videos_base import VideoServiceABC
from invokeai.app.services.videos.videos_common import VideoDTO, video_record_to_dto
from invokeai.app.util.remote_worker_privacy import portable_media_provenance


class VideoService(VideoServiceABC):
    __invoker: Invoker

    def __init__(self) -> None:
        super().__init__()
        # Lock order: video deletion, then database. Hold through staging, commit and
        # rollback so a concurrent cleanup cannot purge files a staged delete restores.
        self._delete_lock = RLock()

    def start(self, invoker: Invoker) -> None:
        self.__invoker = invoker

    @contextmanager
    def _staged_delete_lock(self) -> Iterator[None]:
        # A second service sharing this store must not repair files moved aside by a pending delete.
        with self._delete_lock, self.__invoker.services.video_files.staged_delete_lock:
            yield

    def create(
        self,
        source_path: Path,
        width: int,
        height: int,
        duration: float,
        fps: Optional[float],
        video_origin: ResourceOrigin,
        video_category: ImageCategory,
        node_id: Optional[str] = None,
        session_id: Optional[str] = None,
        board_id: Optional[str] = None,
        is_intermediate: Optional[bool] = False,
        metadata: Optional[str] = None,
        workflow: Optional[str] = None,
        graph: Optional[str] = None,
        user_id: Optional[str] = None,
        first_frame: Optional[Image.Image] = None,
        move_source: bool = True,
        project_id: Optional[str] = None,
        created_at: Optional[datetime] = None,
        upload: UploadRequest | None = None,
        *,
        authorize_board: bool = False,
        strict_provenance: bool = False,
    ) -> VideoDTO:
        if upload is not None and authorize_board:
            raise ValueError("Direct upload and background board authorization are mutually exclusive")
        if video_origin not in ResourceOrigin:
            raise InvalidOriginException
        if video_category not in ImageCategory:
            raise InvalidImageCategoryException

        # Runtime dispatch settings are private, not part of portable authoring provenance.
        portable_workflow = portable_media_provenance(workflow)
        portable_graph = portable_media_provenance(graph)
        strict_provenance = strict_provenance or portable_workflow != workflow or portable_graph != graph
        workflow, graph = portable_workflow, portable_graph

        video_name = self.__invoker.services.names.create_video_name()

        # Reuse the image subfolder strategy for video organization.
        from invokeai.app.services.image_files.image_subfolder_strategy import create_subfolder_strategy

        strategy_name = self.__invoker.services.configuration.image_subfolder_strategy
        strategy = create_subfolder_strategy(strategy_name)
        stated_created_at = resolve_created_at(created_at, is_intermediate)
        video_subfolder = strategy.get_subfolder(
            video_name, video_category, is_intermediate or False, created_at=stated_created_at
        )

        record_saved = False
        board_attached = False
        repairing = upload is not None and upload.interrupted_name is not None
        try:

            def save_file(journal: object | None) -> None:
                self.__invoker.services.video_files.save(
                    source_path=source_path,
                    video_name=video_name,
                    video_subfolder=video_subfolder,
                    metadata=metadata,
                    workflow=workflow,
                    graph=graph,
                    first_frame=first_frame,
                    move_source=move_source and not repairing,
                    duration=duration,
                    fps=fps,
                    strict_provenance=strict_provenance,
                    **({"upload_journal": journal} if journal is not None else {}),
                )

            with save_media_files(
                self.__invoker.services,
                "video",
                video_name,
                video_subfolder,
                user_id,
                upload,
                save_file,
                video_source=source_path,
                repair_lock=self._staged_delete_lock(),
            ):
                self.__invoker.services.video_records.save(
                    video_name=video_name,
                    video_origin=video_origin,
                    video_category=video_category,
                    width=width,
                    height=height,
                    duration=duration,
                    fps=fps,
                    has_workflow=workflow is not None or graph is not None,
                    is_intermediate=is_intermediate,
                    node_id=node_id,
                    metadata=metadata,
                    session_id=session_id,
                    user_id=user_id,
                    video_subfolder=video_subfolder,
                    project_id=project_id,
                    created_at=stated_created_at,
                    upload=upload,
                    board_id_to_authorize=board_id if authorize_board else None,
                )
                record_saved = True
                if board_id is not None and upload is None and not authorize_board:
                    # Board attachment is deliberately best-effort, mirroring ImageService.create:
                    # this is reachable when the board is deleted between the caller's access
                    # check and this insert, and failing the whole create here would destroy a
                    # just-generated video over a cosmetic categorization problem. The returned
                    # DTO reports the video's *actual* board (None on fallback), so callers are
                    # not told the attachment succeeded.
                    try:
                        self.__invoker.services.board_video_records.add_video_to_board(
                            board_id=board_id, video_name=video_name
                        )
                        board_attached = True
                    except Exception as e:
                        self.__invoker.services.logger.warning(f"Failed to add video to board {board_id}: {str(e)}")
            self._record_file_size(video_name, video_subfolder)

            video_dto = self.get_dto(video_name)
            if upload is None:
                self._on_changed(video_dto)
        except VideoRecordSaveException:
            self.__invoker.services.logger.error("Failed to save video record")
            raise
        except Exception as e:
            if upload is not None:
                # The upload journal owns file cleanup. A committed receipt must survive later failures.
                raise
            # Roll back any DB-side state we created so the gallery doesn't end up with a
            # ghost record whose file endpoints 404. Most commonly triggered by
            # VideoFileSaveException (disk save or sidecar write failure), but we also
            # need to unwind on any unexpected post-record failure.
            if board_attached:
                try:
                    self.__invoker.services.board_video_records.remove_video_from_board(video_name=video_name)
                except Exception as rollback_err:
                    self.__invoker.services.logger.error(
                        f"Failed to roll back board attachment for {video_name}: {str(rollback_err)}"
                    )
            if record_saved:
                try:
                    self.__invoker.services.video_records.delete(video_name)
                except Exception as rollback_err:
                    self.__invoker.services.logger.error(
                        f"Failed to roll back video record for {video_name}: {str(rollback_err)}"
                    )
            # The disk layer cleans up after itself when the save fails, but a failure
            # after a successful file save (e.g. building the DTO) would still leave the
            # files on disk with no record pointing at them. delete() skips files that
            # don't exist, so this is a no-op when nothing was written.
            try:
                self.__invoker.services.video_files.delete(video_name, video_subfolder=video_subfolder)
            except Exception as rollback_err:
                self.__invoker.services.logger.error(
                    f"Failed to roll back video files for {video_name}: {str(rollback_err)}"
                )
            if isinstance(e, VideoFileSaveException):
                self.__invoker.services.logger.error("Failed to save video file")
            else:
                self.__invoker.services.logger.error(f"Problem saving video record and file: {str(e)}")
            raise

        if upload is not None:
            self._on_changed(video_dto)
        return video_dto

    def _record_file_size(self, video_name: str, video_subfolder: str) -> None:
        """Best-effort size accounting; an unmeasured row reads as unknown, never zero."""
        try:
            size = self.__invoker.services.video_files.get_file_size_bytes(video_name, video_subfolder=video_subfolder)
            self.__invoker.services.video_records.set_file_size_bytes(video_name, size)
        except Exception as e:
            self.__invoker.services.logger.warning(f"Failed to record the file size of video {video_name}: {e}")

    def copy(self, source_video_name: str, board_id: Optional[str] = None, user_id: Optional[str] = None) -> VideoDTO:
        """Duplicate a video without moving the source or exposing partial attachment semantics.

        A lost board attachment is fatal here as it is for images, but it is caught *after* the copy
        rather than before: this path goes through ``create``, which deliberately swallows a failed
        attachment so a freshly generated video is never lost to it. That leaves no way to refuse up
        front, so the copy is made and then withdrawn — through ``delete``, which takes the files
        with the record.
        """
        record = self.get_record(source_video_name)
        metadata = self.get_metadata(source_video_name)
        first_frame: Optional[Image.Image] = None

        try:
            thumbnail_path = Path(self.get_path(source_video_name, thumbnail=True))
            if thumbnail_path.exists():
                with Image.open(thumbnail_path) as thumbnail:
                    first_frame = thumbnail.copy()
        except Exception:
            # A thumbnail is an optimization only. ``create`` extracts a representative frame when absent.
            first_frame = None

        created = self.create(
            source_path=Path(self.get_path(source_video_name)),
            width=record.width,
            height=record.height,
            duration=record.duration,
            fps=record.fps,
            video_origin=record.video_origin,
            video_category=record.video_category,
            board_id=board_id,
            is_intermediate=False,
            metadata=metadata.model_dump_json() if metadata is not None else None,
            workflow=self.get_workflow(source_video_name),
            graph=self.get_graph(source_video_name),
            user_id=user_id,
            first_frame=first_frame,
            # The source path belongs to this service; a copy may never consume it.
            move_source=False,
            # The copy sorts where the source did.
            created_at=source_created_at(record.created_at),
        )

        if board_id is not None and created.board_id != board_id:
            try:
                self.delete(created.video_name)
            except Exception as cleanup_error:
                self.__invoker.services.logger.error(
                    f"Failed to remove video copy {created.video_name} after board attachment failed: {cleanup_error}"
                )
            raise RuntimeError(f"Copy of {source_video_name} did not reach board {board_id}")

        return created

    def update(self, video_name: str, changes: VideoRecordChanges) -> VideoDTO:
        try:
            self.__invoker.services.video_records.update(video_name, changes)
            video_dto = self.get_dto(video_name)
            self._on_changed(video_dto)
            return video_dto
        except VideoRecordNotFoundException:
            # The UPDATE matches no row without raising; the read-back is what finds the video gone.
            self.__invoker.services.logger.debug(f"Video record not found: {video_name}")
            raise
        except VideoRecordSaveException:
            self.__invoker.services.logger.error("Failed to update video record")
            raise
        except Exception as e:
            self.__invoker.services.logger.error("Problem updating video record")
            raise e

    def set_starred(self, video_names: list[str], starred: bool) -> MediaBatchOutcome:
        return update_by_names(
            video_names,
            lambda name: self.update(name, VideoRecordChanges(starred=starred)).board_id,
            VideoRecordNotFoundException,
        )

    def get_record(self, video_name: str) -> VideoRecord:
        try:
            return self.__invoker.services.video_records.get(video_name)
        except VideoRecordNotFoundException:
            self.__invoker.services.logger.error("Video record not found")
            raise
        except Exception as e:
            self.__invoker.services.logger.error("Problem getting video record")
            raise e

    def get_dto(self, video_name: str) -> VideoDTO:
        try:
            video_record = self.__invoker.services.video_records.get(video_name)
            return video_record_to_dto(
                video_record=video_record,
                video_url=self.__invoker.services.urls.get_video_url(video_name),
                thumbnail_url=self.__invoker.services.urls.get_video_url(video_name, thumbnail=True),
                board_id=self.__invoker.services.board_video_records.get_board_for_video(video_name),
            )
        except VideoRecordNotFoundException:
            self.__invoker.services.logger.debug(f"Video record not found: {video_name}")
            raise
        except Exception as e:
            self.__invoker.services.logger.error("Problem getting video DTO")
            raise e

    def get_metadata(self, video_name: str) -> Optional[MetadataField]:
        try:
            return self.__invoker.services.video_records.get_metadata(video_name)
        except VideoRecordNotFoundException:
            self.__invoker.services.logger.error("Video record not found")
            raise
        except Exception as e:
            self.__invoker.services.logger.error("Problem getting video metadata")
            raise e

    def get_workflow(self, video_name: str) -> Optional[str]:
        try:
            record = self.__invoker.services.video_records.get(video_name)
            return self.__invoker.services.video_files.get_workflow(video_name, video_subfolder=record.video_subfolder)
        except VideoFileNotFoundException:
            self.__invoker.services.logger.error("Video file not found")
            raise
        except Exception:
            self.__invoker.services.logger.error("Problem getting video workflow")
            raise

    def get_graph(self, video_name: str) -> Optional[str]:
        try:
            record = self.__invoker.services.video_records.get(video_name)
            return self.__invoker.services.video_files.get_graph(video_name, video_subfolder=record.video_subfolder)
        except VideoFileNotFoundException:
            self.__invoker.services.logger.error("Video file not found")
            raise
        except Exception:
            self.__invoker.services.logger.error("Problem getting video graph")
            raise

    def get_path(self, video_name: str, thumbnail: bool = False) -> str:
        try:
            record = self.__invoker.services.video_records.get(video_name)
            return str(
                self.__invoker.services.video_files.get_path(
                    video_name, thumbnail=thumbnail, video_subfolder=record.video_subfolder
                )
            )
        except Exception as e:
            self.__invoker.services.logger.error("Problem getting video path")
            raise e

    def get_url(self, video_name: str, thumbnail: bool = False) -> str:
        try:
            return self.__invoker.services.urls.get_video_url(video_name, thumbnail=thumbnail)
        except Exception as e:
            self.__invoker.services.logger.error("Problem getting video URL")
            raise e

    def get_many(
        self,
        offset: int = 0,
        limit: int = 10,
        starred_first: bool = True,
        order_dir: SQLiteDirection = SQLiteDirection.Descending,
        video_origin: Optional[ResourceOrigin] = None,
        categories: Optional[list[ImageCategory]] = None,
        is_intermediate: Optional[bool] = None,
        board_id: Optional[str] = None,
        search_term: Optional[str] = None,
        user_id: Optional[str] = None,
        is_admin: bool = False,
    ) -> OffsetPaginatedResults[VideoDTO]:
        try:
            results = self.__invoker.services.video_records.get_many(
                offset,
                limit,
                starred_first,
                order_dir,
                video_origin,
                categories,
                is_intermediate,
                board_id,
                search_term,
                user_id,
                is_admin,
            )
            video_dtos = [
                video_record_to_dto(
                    video_record=r,
                    video_url=self.__invoker.services.urls.get_video_url(r.video_name),
                    thumbnail_url=self.__invoker.services.urls.get_video_url(r.video_name, thumbnail=True),
                    board_id=self.__invoker.services.board_video_records.get_board_for_video(r.video_name),
                )
                for r in results.items
            ]
            return OffsetPaginatedResults[VideoDTO](
                items=video_dtos, offset=results.offset, limit=results.limit, total=results.total
            )
        except Exception as e:
            self.__invoker.services.logger.error("Problem getting paginated video DTOs")
            raise e

    def delete(self, video_name: str) -> None:
        with self._staged_delete_lock():
            token: object | None = None
            record_deleted = False
            try:
                record = self.__invoker.services.video_records.get(video_name)
                token = self.__invoker.services.video_files.stage_delete(
                    video_name, video_subfolder=record.video_subfolder
                )
                self.__invoker.services.video_records.delete(video_name)
                record_deleted = True
                try:
                    self.__invoker.services.video_files.commit_delete(token)
                except Exception as cleanup_error:
                    self.__invoker.services.logger.error(f"Failed to purge staged video files: {cleanup_error}")
                self._on_deleted(video_name)
            except VideoFileDeleteException:
                self.__invoker.services.logger.error("Failed to delete video file")
                raise
            except Exception as e:
                if token is not None and not record_deleted:
                    try:
                        self.__invoker.services.video_files.rollback_delete(token)
                    except Exception as rollback_error:
                        self.__invoker.services.logger.error(f"Failed to restore video files: {rollback_error}")
                self.__invoker.services.logger.error("Problem deleting video record and file")
                raise e

    def delete_intermediates_by_names(
        self, video_names: list[str], guard: Optional[IntermediateDeleteGuard] = None
    ) -> IntermediateDeleteResult:
        with self._delete_lock:
            records = self.__invoker.services.video_records
            files = self.__invoker.services.video_files
            subfolders = records.get_subfolders(video_names)
            if not subfolders:
                return IntermediateDeleteResult()
            return delete_journaled_intermediates(
                subfolders,
                guard,
                JournaledDeleteAdapter(
                    kind="video",
                    begin=files.begin_delete,
                    delete_records=lambda names, g: records.delete_intermediates_by_names(names, guard=g),
                    abandon=files.abandon_delete,
                    commit=lambda token, names: files.commit_delete(token, video_names=names),
                    notify_deleted=self._on_deleted,
                    log_error=self.__invoker.services.logger.error,
                ),
            )

    def delete_many(self, video_names: list[str]) -> MediaBatchOutcome:
        records = self.__invoker.services.video_records
        files = self.__invoker.services.video_files
        boards = self.__invoker.services.board_video_records

        def read(name: str) -> tuple[str, Optional[str]]:
            # Board first: a record deleted between the two reads is then vanished, never reported off its board.
            board_id = boards.get_board_for_video(name)
            subfolder = records.get(name).video_subfolder
            files.validate_delete_paths(name, subfolder)
            return subfolder, board_id

        return delete_by_names(
            video_names,
            BatchDeleteAdapter(
                kind="video",
                not_found=VideoRecordNotFoundException,
                lock=lambda: self._delete_lock,
                read=read,
                begin=files.begin_delete,
                delete_records=records.delete_many,
                abandon=files.abandon_delete,
                commit=files.commit_delete,
                notify_deleted=self._on_deleted,
                log_error=self.__invoker.services.logger.error,
            ),
        )

    def get_video_names(
        self,
        starred_first: bool = True,
        order_dir: SQLiteDirection = SQLiteDirection.Descending,
        video_origin: Optional[ResourceOrigin] = None,
        categories: Optional[list[ImageCategory]] = None,
        is_intermediate: Optional[bool] = None,
        board_id: Optional[str] = None,
        search_term: Optional[str] = None,
        user_id: Optional[str] = None,
        is_admin: bool = False,
    ) -> VideoNamesResult:
        try:
            return self.__invoker.services.video_records.get_video_names(
                starred_first=starred_first,
                order_dir=order_dir,
                video_origin=video_origin,
                categories=categories,
                is_intermediate=is_intermediate,
                board_id=board_id,
                search_term=search_term,
                user_id=user_id,
                is_admin=is_admin,
            )
        except Exception as e:
            self.__invoker.services.logger.error("Problem getting video names")
            raise e
