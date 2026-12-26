"""Service for finding and removing orphaned model files.

Orphaned models are files in the models directory that are not referenced
in the database models table.
"""

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Set

from pydantic import BaseModel, Field

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.model_install.install_staging_ledger import InstallStagingLedger
from invokeai.backend.util.logging import InvokeAILogger

if TYPE_CHECKING:
    from invokeai.app.services.model_records import ModelRecordServiceBase

# Scratch area for operations that must build a model on the models volume before registering it -
# model conversion writes its diffusers copy here. It lives under the models root so the finished
# result can be moved into place without crossing a filesystem boundary, and it is hidden from the
# orphan scan by name (see SKIP_DIRS below).
CONVERSION_SCRATCH_DIRNAME = ".convert_tmp"


class OrphanedModelInfo(BaseModel):
    """Information about an orphaned model directory."""

    path: str = Field(description="Relative path to the orphaned directory from models root")
    absolute_path: str = Field(description="Absolute path to the orphaned directory")
    files: list[str] = Field(description="List of model files in this directory")
    size_bytes: int = Field(description="Total size of all files in bytes")


class OrphanedModelsService:
    """Service for finding and removing orphaned model files."""

    # Common model file extensions
    MODEL_EXTENSIONS = {
        ".safetensors",
        ".ckpt",
        ".pt",
        ".pth",
        ".bin",
        ".onnx",
        ".gguf",
    }

    # Directories to skip during scan. An "orphan" is a model file with no database record, which
    # is also an exact description of a model an operation is midway through writing - so any
    # scratch area under the models root has to be listed here, or a scan taken during that
    # operation reports its working directory and the delete route rmtrees it mid-write.
    SKIP_DIRS = {
        ".download_cache",
        ".convert_cache",
        CONVERSION_SCRATCH_DIRNAME,
        "__pycache__",
        ".git",
    }

    def __init__(self, config: InvokeAIAppConfig, store: "ModelRecordServiceBase"):
        """Initialize the service.

        Args:
            config: Application configuration containing models path
            store: The model records, whose files are not orphans
        """
        self._config = config
        self._store = store
        self._logger = InvokeAILogger.get_logger(self.__class__.__name__)

    def find_orphaned_models(self) -> list[OrphanedModelInfo]:
        """Find all orphaned model directories.

        Returns:
            List of OrphanedModelInfo objects describing orphaned directories
        """
        models_path = self._config.models_path.resolve()
        ledger = InstallStagingLedger(models_path, self._logger)

        # Get all model directories registered in the database
        db_model_directories = self._get_registered_model_directories(models_path)

        # Find all model files on disk
        disk_model_files = self._get_all_model_files(models_path)

        # Find orphaned files (files not under any registered model directory)
        orphaned_files = set()
        for disk_file in disk_model_files:
            is_under_model_dir = False
            for model_dir in db_model_directories:
                try:
                    # Check if disk_file is under model_dir
                    disk_file.relative_to(model_dir)
                    is_under_model_dir = True
                    break
                except ValueError:
                    # Not under this model directory, continue checking
                    continue

            if not is_under_model_dir:
                orphaned_files.add(disk_file)

        # Group orphaned files by their top-level directory
        orphaned_dirs_map: dict[Path, list[Path]] = {}
        for orphaned_file in orphaned_files:
            # Get the top-level directory relative to models_path
            try:
                rel_path = orphaned_file.relative_to(models_path)
                if rel_path.parts:
                    top_level_dir = models_path / rel_path.parts[0]
                    if top_level_dir not in orphaned_dirs_map:
                        orphaned_dirs_map[top_level_dir] = []
                    orphaned_dirs_map[top_level_dir].append(orphaned_file)
            except ValueError:
                # File is outside models_path, skip it
                continue

        # Convert to OrphanedModelInfo objects
        result = []
        for dir_path, files in orphaned_dirs_map.items():
            # An install or orphan deletion owns the directory or something in it, or it holds recovery data.
            if ledger.is_protected(dir_path):
                continue
            # Calculate total size
            total_size = sum(f.stat().st_size for f in files if f.exists())

            # Get relative file paths
            file_names = [str(f.relative_to(dir_path)) for f in files]

            result.append(
                OrphanedModelInfo(
                    path=str(dir_path.relative_to(models_path)),
                    absolute_path=str(dir_path),
                    files=file_names,
                    size_bytes=total_size,
                )
            )

        # A staging directory whose install marker is unusable holds no resumable install and no model files yet, often
        # only partial downloads. Startup keeps it rather than guess, so it is offered here.
        reported = {Path(info.absolute_path) for info in result}
        for staging_dir in ledger.abandoned_staging(db_model_directories):
            staging_dir = staging_dir.resolve()
            if staging_dir in reported:
                continue
            staged_files: list[str] = []
            staged_size = 0
            for path in staging_dir.rglob("*"):
                # A concurrent orphan deletion may remove files while this lists them.
                try:
                    if not path.is_file():
                        continue
                    staged_size += path.stat().st_size
                except OSError:
                    continue
                staged_files.append(str(path.relative_to(staging_dir)))
            result.append(
                OrphanedModelInfo(
                    path=str(staging_dir.relative_to(models_path)),
                    absolute_path=str(staging_dir),
                    files=staged_files,
                    size_bytes=staged_size,
                )
            )

        return result

    def delete_orphaned_models(self, orphaned_paths: list[str]) -> dict[str, str]:
        """Delete the specified orphaned model directories.

        Args:
            orphaned_paths: List of relative paths to delete (relative to models root)

        Returns:
            Dictionary mapping paths to status messages ("deleted" or error message)
        """
        models_path = self._config.models_path.resolve()
        ledger = InstallStagingLedger(models_path, self._logger)
        conversion_scratch_path = (models_path / CONVERSION_SCRATCH_DIRNAME).resolve()
        results = {}

        for rel_path in orphaned_paths:
            try:
                # Safety check: ensure path is under models directory
                full_path = (models_path / rel_path).resolve()
                try:
                    full_path.relative_to(models_path)
                except ValueError:
                    results[rel_path] = "error: path is not under models directory"
                    continue

                if full_path == models_path:
                    results[rel_path] = "error: cannot delete the models directory"
                    continue

                try:
                    full_path.relative_to(conversion_scratch_path)
                except ValueError:
                    pass
                else:
                    results[rel_path] = "error: path is reserved for active conversion"
                    continue

                if ledger.is_protected(full_path):
                    results[rel_path] = "error: path is reserved by an active install or install recovery"
                    continue

                if not full_path.exists():
                    results[rel_path] = "error: path does not exist"
                    continue

                claim_root = models_path / full_path.relative_to(models_path).parts[0]
                # Claim deletion atomically so a local install cannot start using this source after the check.
                try:
                    claim = ledger.claim(claim_root)
                except FileExistsError:
                    results[rel_path] = "error: path is reserved by an active install or install recovery"
                    continue
                with claim:
                    if self._contains_registered_model(claim_root.resolve(), models_path):
                        results[rel_path] = "error: path is registered or contains a registered model"
                        continue
                    shutil.rmtree(full_path)
                    results[rel_path] = "deleted"

            except Exception as e:
                results[rel_path] = f"error: {str(e)}"

        return results

    def _get_registered_model_paths(self, models_dir: Path) -> Set[Path]:
        """Get every registered model path, also one whose config no longer validates."""
        model_paths = set()
        for path_str in self._store.get_model_paths():
            if not path_str:
                continue
            path = Path(path_str)
            if not path.is_absolute():
                path = models_dir / path
            model_paths.add(path.resolve())
        return model_paths

    def _get_registered_model_directories(self, models_dir: Path) -> Set[Path]:
        """Get the set of top-level model directories from the database."""
        model_directories = set()

        for full_path in self._get_registered_model_paths(models_dir):
            try:
                rel_path = full_path.relative_to(models_dir)
                if rel_path.parts:
                    top_level_dir = models_dir / rel_path.parts[0]
                    model_directories.add(top_level_dir.resolve())
            except ValueError:
                # Path is not relative to models_dir
                model_directories.add(full_path)

        return model_directories

    def _contains_registered_model(self, path: Path, models_dir: Path) -> bool:
        """Whether a path contains, or is inside, a registered model path."""
        return any(
            path.is_relative_to(model_path) or model_path.is_relative_to(path)
            for model_path in self._get_registered_model_paths(models_dir)
        )

    def _get_all_model_files(self, models_path: Path) -> Set[Path]:
        """Get all model files in the models directory."""
        model_files = set()

        for item in models_path.rglob("*"):
            # Skip directories we don't want to scan
            if any(skip_dir in item.parts for skip_dir in self.SKIP_DIRS):
                continue

            if item.is_file() and item.suffix.lower() in self.MODEL_EXTENSIONS:
                model_files.add(item.resolve())

        return model_files
