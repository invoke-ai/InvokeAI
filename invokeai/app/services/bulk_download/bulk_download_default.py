import os
import threading
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Optional, Union
from zipfile import ZipFile

from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException
from invokeai.app.services.bulk_download.bulk_download_base import BulkDownloadBase
from invokeai.app.services.bulk_download.bulk_download_common import (
    DEFAULT_BULK_DOWNLOAD_ID,
    BulkDownloadBusyError,
    BulkDownloadException,
    BulkDownloadParametersException,
    BulkDownloadTargetException,
)
from invokeai.app.services.image_files.image_files_common import ImageFileNotFoundException
from invokeai.app.services.image_records.image_records_common import ImageRecordNotFoundException
from invokeai.app.services.images.images_common import ImageDTO, ImageExportFormat, ImageExportUnavailableError
from invokeai.app.services.invoker import Invoker
from invokeai.app.util.misc import uuid_string
from invokeai.backend.image_util.raster.descriptor import RasterConversionError
from invokeai.backend.image_util.raster.png_codec import PngCodecError
from invokeai.backend.image_util.raster.precise_asset import PreciseAssetError

# Safety bound on how long `stop` waits for a running job. The normal wait is the image being encoded, because the job
# removes its part file itself and Windows cannot delete the temp directory while that file is open.
_STOP_JOIN_SECONDS = 600.0

# Image failures that leave the gallery file in the archive, with one warning. A missing record is not among them.
_PNG16_FALLBACK_ERRORS = (
    RasterConversionError,
    PreciseAssetError,
    PngCodecError,
    ImageFileNotFoundException,
    OSError,
    MemoryError,
)

# Board names may be far longer than a filename allows. The archive name is "<board name>_<uuid>.zip", which must stay
# within the 255-byte filename limit and, on Windows without long paths, MAX_PATH including the temp-dir prefix. The
# uuid keeps truncated names unique.
MAX_BOARD_NAME_BYTES = 100

# A live poller renews its download's lease every ~2s, so one idle this long has lost its client.
ORPHAN_AFTER_SECONDS = 10


@dataclass
class _DownloadRecord:
    owner: str
    # None until a client first polls: clients that wait for the completion event never poll, so are not orphans.
    last_seen: Optional[float] = None


class BulkDownloadService(BulkDownloadBase):
    def start(self, invoker: Invoker) -> None:
        self._invoker = invoker

    def __init__(self):
        self._temp_directory = TemporaryDirectory()
        self._bulk_downloads_folder = Path(self._temp_directory.name) / "bulk_downloads"
        self._bulk_downloads_folder.mkdir(parents=True, exist_ok=True)
        # Owner and lease per download. The handler and the route handlers run concurrently in the threadpool.
        self._downloads: dict[str, _DownloadRecord] = {}
        # The item holding the single 16-bit job. Its encodes run outside the image service's export slot, so this
        # bounds them to one image in memory next to at most one single export.
        self._png16_job: Optional[str] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._threads: set[threading.Thread] = set()

    def start_job(
        self,
        image_names: Optional[list[str]],
        board_id: Optional[str],
        bulk_download_item_id: str,
        user_id: str,
        export_format: Optional[ImageExportFormat] = None,
        uncategorized_owner_id: Optional[str] = None,
    ) -> None:
        # Not a Starlette background task: the server waits for those before it shuts the services down, so `stop`
        # would only run after a long archive had finished.
        item_name = bulk_download_item_id + ".zip"
        with self._lock:
            if export_format is ImageExportFormat.PNG16:
                if self._png16_job is not None:
                    raise BulkDownloadBusyError()
                self._png16_job = item_name
        # Known before the response, so a client polling at once sees "not ready" rather than "gone".
        self.register(item_name, user_id)
        thread = threading.Thread(
            target=self._run_job,
            args=(image_names, board_id, bulk_download_item_id, user_id, export_format, uncategorized_owner_id),
            name=f"bulk-download-{bulk_download_item_id}",
            daemon=True,
        )
        with self._lock:
            self._threads.add(thread)
        try:
            thread.start()
        except BaseException:
            with self._lock:
                self._threads.discard(thread)
                if self._png16_job == item_name:
                    self._png16_job = None
            self._forget(item_name)
            raise

    def _run_job(self, *args) -> None:
        try:
            self.handler(*args)
        except Exception:
            # The handler has signalled the failure; the thread has nobody to re-raise to.
            self._invoker.services.logger.exception("Bulk download job failed")
        finally:
            with self._lock:
                self._threads.discard(threading.current_thread())

    def handler(
        self,
        image_names: Optional[list[str]],
        board_id: Optional[str],
        bulk_download_item_id: Optional[str],
        user_id: str = "system",
        export_format: Optional[ImageExportFormat] = None,
        uncategorized_owner_id: Optional[str] = None,
    ) -> None:
        bulk_download_id: str = DEFAULT_BULK_DOWNLOAD_ID
        bulk_download_item_id = bulk_download_item_id or uuid_string()
        bulk_download_item_name = bulk_download_item_id + ".zip"

        # `start_job` registers before the thread runs; direct callers rely on this.
        self.register(bulk_download_item_name, user_id)

        self._signal_job_started(bulk_download_id, bulk_download_item_id, bulk_download_item_name, user_id)

        try:
            image_dtos: list[ImageDTO] = []

            if board_id:
                image_dtos = self._board_handler(board_id, uncategorized_owner_id)
            elif image_names:
                image_dtos = self._image_handler(image_names)
            else:
                raise BulkDownloadParametersException()

            bulk_download_item_name: str = self._create_zip_file(image_dtos, bulk_download_item_id, export_format)
            self._signal_job_completed(bulk_download_id, bulk_download_item_id, bulk_download_item_name, user_id)
        except (
            ImageRecordNotFoundException,
            BoardRecordNotFoundException,
            BulkDownloadException,
            BulkDownloadParametersException,
        ) as e:
            self._forget(bulk_download_item_name)
            self._signal_job_failed(bulk_download_id, bulk_download_item_id, bulk_download_item_name, e, user_id)
        except Exception as e:
            self._forget(bulk_download_item_name)
            self._signal_job_failed(bulk_download_id, bulk_download_item_id, bulk_download_item_name, e, user_id)
            self._invoker.services.logger.error("Problem bulk downloading images.")
            raise e
        finally:
            with self._lock:
                if self._png16_job == bulk_download_item_name:
                    self._png16_job = None

    def _image_handler(self, image_names: list[str]) -> list[ImageDTO]:
        return [self._invoker.services.images.get_dto(image_name) for image_name in image_names]

    def _board_handler(self, board_id: str, uncategorized_owner_id: Optional[str]) -> list[ImageDTO]:
        # "none" spans every account's uncategorized images, so it is scoped to the owner. A real board was
        # authorized as a whole, so a shared board keeps every contributor's images.
        image_names = self._invoker.services.board_image_records.get_all_board_image_names_for_board(
            board_id,
            categories=None,
            is_intermediate=None,
            user_id=uncategorized_owner_id if board_id == "none" else None,
        )
        return self._image_handler(image_names)

    def generate_item_id(self, board_id: Optional[str]) -> str:
        return uuid_string() if board_id is None else self._get_clean_board_name(board_id) + "_" + uuid_string()

    def _get_clean_board_name(self, board_id: str) -> str:
        if board_id == "none":
            return "Uncategorized"

        clean_name = self._clean_string_to_path_safe(self._invoker.services.board_records.get(board_id).board_name)
        # Cut by UTF-8 bytes (the filesystem limit) without splitting a character; a cut can leave trailing spaces.
        return clean_name.encode("utf-8")[:MAX_BOARD_NAME_BYTES].decode("utf-8", "ignore").rstrip()

    def _create_zip_file(
        self, image_dtos: list[ImageDTO], bulk_download_item_id: str, export_format: Optional[ImageExportFormat] = None
    ) -> str:
        """
        Create a zip file containing the images specified by the given image names or board id.
        If download with the same bulk_download_id already exists, it will be overwritten.

        :return: The name of the zip file.
        """
        zip_file_name = bulk_download_item_id + ".zip"
        zip_file_path = self._bulk_downloads_folder / (zip_file_name)

        # Clients poll for the final name, so it must only appear once the archive is complete. The ".partial" name
        # fails get_path's ".zip" check, and the rename within the same folder is atomic. The temp name is short and
        # independent of the item id, so it never adds to the archive name's length.
        partial_path = self._bulk_downloads_folder / f"{uuid_string()}.zip.partial"
        try:
            with ZipFile(partial_path, "w") as zip_file:
                for image_dto in image_dtos:
                    if self._stop_event.is_set():
                        raise BulkDownloadException("The bulk download was stopped")
                    image_zip_path = Path(image_dto.image_category.value) / image_dto.image_name
                    if export_format is ImageExportFormat.PNG16 and self._write_png16(zip_file, image_dto):
                        continue
                    image_disk_path = self._invoker.services.images.get_path(image_dto.image_name)
                    zip_file.write(image_disk_path, arcname=image_zip_path)
            os.replace(partial_path, zip_file_path)
        except BaseException:
            partial_path.unlink(missing_ok=True)
            raise

        return str(zip_file_name)

    def _write_png16(self, zip_file: ZipFile, image_dto: ImageDTO) -> bool:
        """Stores the image's 16-bit PNG in the zip. Returns False when the gallery file is to be stored instead:
        silently for an image without an exportable precise asset, with one warning when the encode fails.

        Only this job encodes, so one image's bytes are in memory at a time; they are dropped before the next."""
        image_name = image_dto.image_name
        try:
            content = self._invoker.services.images.encode_png16(image_name)
        except ImageExportUnavailableError:
            return False
        except _PNG16_FALLBACK_ERRORS as e:
            self._invoker.services.logger.warning(
                f"Bulk download: the 16-bit PNG of {image_name} could not be made, so the archive holds its gallery "
                f"file: {e}"
            )
            return False
        arcname = Path(image_dto.image_category.value) / f"{Path(image_name).stem}-16bit.png"
        zip_file.writestr(str(arcname), content)
        return True

    # from https://stackoverflow.com/questions/7406102/create-sane-safe-filename-from-any-unsafe-string
    def _clean_string_to_path_safe(self, s: str) -> str:
        """Clean a string to be path safe."""
        return "".join([c for c in s if c.isalpha() or c.isdigit() or c == " " or c == "_" or c == "-"]).rstrip()

    def _signal_job_started(
        self,
        bulk_download_id: str,
        bulk_download_item_id: str,
        bulk_download_item_name: str,
        user_id: str = "system",
    ) -> None:
        """Signal that a bulk download job has started."""
        if self._invoker:
            assert bulk_download_id is not None
            self._invoker.services.events.emit_bulk_download_started(
                bulk_download_id, bulk_download_item_id, bulk_download_item_name, user_id=user_id
            )

    def _signal_job_completed(
        self,
        bulk_download_id: str,
        bulk_download_item_id: str,
        bulk_download_item_name: str,
        user_id: str = "system",
    ) -> None:
        """Signal that a bulk download job has completed."""
        if self._invoker:
            assert bulk_download_id is not None
            assert bulk_download_item_name is not None
            self._invoker.services.events.emit_bulk_download_complete(
                bulk_download_id, bulk_download_item_id, bulk_download_item_name, user_id=user_id
            )

    def _signal_job_failed(
        self,
        bulk_download_id: str,
        bulk_download_item_id: str,
        bulk_download_item_name: str,
        exception: Exception,
        user_id: str = "system",
    ) -> None:
        """Signal that a bulk download job has failed."""
        if self._invoker:
            assert bulk_download_id is not None
            assert exception is not None
            self._invoker.services.events.emit_bulk_download_error(
                bulk_download_id, bulk_download_item_id, bulk_download_item_name, str(exception), user_id=user_id
            )

    def stop(self, *args, **kwargs):
        self._stop_event.set()
        with self._lock:
            threads = list(self._threads)
        for thread in threads:
            if thread is threading.current_thread():
                continue
            # The job ends after the image it is encoding and removes its part file; the directory cannot be
            # deleted before that on Windows.
            thread.join(timeout=_STOP_JOIN_SECONDS)
            if thread.is_alive():
                self._invoker.services.logger.warning(f"Bulk download job {thread.name} did not end at shutdown")
        try:
            self._temp_directory.cleanup()
        except OSError as e:
            self._invoker.services.logger.warning(f"Could not remove the bulk download directory: {e}")

    def register(self, bulk_download_item_name: str, user_id: str) -> None:
        with self._lock:
            self._downloads.setdefault(bulk_download_item_name, _DownloadRecord(owner=user_id))

    def get_owner(self, bulk_download_item_name: str) -> Optional[str]:
        with self._lock:
            record = self._downloads.get(bulk_download_item_name)
            return record.owner if record else None

    def take_ready(self, bulk_download_item_name: str) -> Optional[str]:
        with self._lock:
            record = self._downloads.get(bulk_download_item_name)
            if record is None:
                return None
            record.last_seen = monotonic()
            try:
                path = self.get_path(bulk_download_item_name)
            except BulkDownloadTargetException:
                return None
            # Served from here on: one taker only, and a transfer outlasting the lease cannot be claimed.
            del self._downloads[bulk_download_item_name]
            return path

    def claim_orphaned(self, user_id: str) -> list[str]:
        with self._lock:
            now = monotonic()
            claimed = [
                name
                for name, record in self._downloads.items()
                if record.owner == user_id
                and record.last_seen is not None
                and now - record.last_seen > ORPHAN_AFTER_SECONDS
            ]
            for name in claimed:
                self._downloads[name].last_seen = now
            return claimed

    def _forget(self, bulk_download_item_name: str) -> None:
        with self._lock:
            self._downloads.pop(bulk_download_item_name, None)

    def delete(self, bulk_download_item_name: str) -> None:
        path = self.get_path(bulk_download_item_name)
        self._forget(bulk_download_item_name)
        Path(path).unlink()

    def get_path(self, bulk_download_item_name: str) -> str:
        path = str(self._bulk_downloads_folder / bulk_download_item_name)
        if not self._is_valid_path(path):
            raise BulkDownloadTargetException()
        return path

    def _is_valid_path(self, path: Union[str, Path]) -> bool:
        """Validates the path given for a bulk download."""
        path = path if isinstance(path, Path) else Path(path)

        # Resolve the path to handle any path traversal attempts (e.g., ../)
        resolved_path = path.resolve()

        # The path may not traverse out of the bulk downloads folder or its subfolders
        does_not_traverse = resolved_path.parent == self._bulk_downloads_folder.resolve()

        # The path must exist and be a .zip file
        does_exist = resolved_path.exists()
        is_zip_file = resolved_path.suffix == ".zip"

        return does_exist and is_zip_file and does_not_traverse
