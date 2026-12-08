import os
import shutil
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
    BulkDownloadException,
    BulkDownloadParametersException,
    BulkDownloadTargetException,
)
from invokeai.app.services.image_records.image_records_common import ImageRecordNotFoundException
from invokeai.app.services.images.images_common import ImageDTO
from invokeai.app.services.invoker import Invoker
from invokeai.app.util.misc import uuid_string

_ZIP_STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MiB copy buffer for streaming remote objects into the zip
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
        self._lock = threading.Lock()

    def handler(
        self,
        image_names: Optional[list[str]],
        board_id: Optional[str],
        bulk_download_item_id: Optional[str],
        user_id: str = "system",
        uncategorized_owner_id: Optional[str] = None,
    ) -> None:
        bulk_download_id: str = DEFAULT_BULK_DOWNLOAD_ID
        bulk_download_item_id = bulk_download_item_id or uuid_string()
        bulk_download_item_name = bulk_download_item_id + ".zip"

        # The route registers before scheduling; direct callers rely on this.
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

            bulk_download_item_name: str = self._create_zip_file(image_dtos, bulk_download_item_id)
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

    def _create_zip_file(self, image_dtos: list[ImageDTO], bulk_download_item_id: str) -> str:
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
        image_files = self._invoker.services.image_files
        try:
            with ZipFile(partial_path, "w") as zip_file:
                for image_dto in image_dtos:
                    image_zip_path = Path(image_dto.image_category.value) / image_dto.image_name
                    # POSIX form so zip entry names use "/" on every platform.
                    arcname = image_zip_path.as_posix()
                    local_path = image_files.get_local_path(
                        image_dto.image_name, image_subfolder=image_dto.image_subfolder
                    )
                    if local_path is not None and local_path.is_file():
                        zip_file.write(local_path, arcname=arcname)
                    else:
                        # Remote backend (e.g. S3), or a disk path whose file is missing: stream the object into the
                        # zip in chunks instead of buffering it.
                        src = image_files.open_stream(image_dto.image_name, image_subfolder=image_dto.image_subfolder)
                        try:
                            with zip_file.open(arcname, "w") as dst:
                                shutil.copyfileobj(src, dst, length=_ZIP_STREAM_CHUNK_SIZE)
                        finally:
                            src.close()
            os.replace(partial_path, zip_file_path)
        except BaseException:
            partial_path.unlink(missing_ok=True)
            raise

        return str(zip_file_name)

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
        self._temp_directory.cleanup()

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
