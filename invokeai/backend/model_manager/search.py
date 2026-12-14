"""
Abstract base class and implementation for recursive directory search for models.

Example usage:
```
    from invokeai.backend.model_manager import ModelSearch, ModelProbe

    def find_main_models(model: Path) -> bool:
        info = ModelProbe.probe(model)
        if info.model_type == 'main' and info.base_type == 'sd-1':
            return True
        else:
            return False

    search = ModelSearch(on_model_found=report_it)
    found = search.search('/tmp/models')
    print(found)   #  list of matching model paths
    print(search.stats)  #  search stats
```
"""

import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from invokeai.backend.util.logging import InvokeAILogger


@dataclass
class SearchStats:
    """Statistics about the search.

    Attributes:
        items_scanned: number of items scanned
        models_found: number of models found
        models_filtered: number of models that passed the filter
    """

    items_scanned = 0
    models_found = 0
    models_filtered = 0


class ModelSearchCancelled(Exception):
    """Raised out of `ModelSearch.search` when its `should_stop` predicate turns true mid-walk."""


class ModelSearch:
    """Searches a directory tree for models, using a callback to filter the results.

    Usage:
        search = ModelSearch()
        search.on_model_found = lambda path : 'anime' in path.as_posix()
        found = search.search(Path('/tmp/models1'))
    """

    def __init__(
        self,
        on_search_started: Optional[Callable[[Path], None]] = None,
        on_model_found: Optional[Callable[[Path], bool]] = None,
        on_search_completed: Optional[Callable[[set[Path]], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Create a new ModelSearch object.

        Args:
            on_search_started: callback to be invoked when the search starts
            on_model_found: callback to be invoked when a model is found. The callback should return True if the model
                should be included in the results.
            on_search_completed: callback to be invoked when the search is completed
            should_stop: polled before each directory is walked; returning True abandons the search with
                `ModelSearchCancelled` (a scan whose requester has gone away should not keep crawling the disk).
        """
        self.stats = SearchStats()
        self.logger = InvokeAILogger.get_logger()
        self.on_search_started = on_search_started
        self.on_model_found = on_model_found
        self.on_search_completed = on_search_completed
        self.should_stop = should_stop
        self.models_found: set[Path] = set()
        self._visited_dirs: set[str] = set()

    def search_started(self) -> None:
        self.models_found = set()
        self._visited_dirs = set()
        if self.on_search_started:
            self.on_search_started(self._directory)

    def model_found(self, model: Path) -> None:
        self.stats.models_found += 1
        if self.on_model_found is None or self.on_model_found(model):
            self.stats.models_filtered += 1
            self.models_found.add(model)

    def search_completed(self) -> None:
        if self.on_search_completed is not None:
            self.on_search_completed(self.models_found)

    def search(self, directory: Path) -> set[Path]:
        self._directory = Path(directory)
        self._directory = self._directory.resolve()
        self.stats = SearchStats()  # zero out
        self.search_started()  # This will initialize _models_found to empty
        self._walk_directory(self._directory)
        self._visited_dirs = set()  # one entry per directory walked; only the walk needs it
        self.search_completed()
        return self.models_found

    def _walk_directory(self, root: Path, max_depth: int = 20) -> None:
        """Walk the directory tree breadth-first, looking for models.

        The same directory can be reached more than once when it is symlinked into several places, which is how
        tools like Stability Matrix share one model directory between apps. Each physical directory is walked once,
        so a model behind a link is reported once, and symlink cycles end. Breadth-first order makes that one visit
        the shallowest: a directory first reached past `max_depth` would otherwise hide a shorter path to it.
        """
        pending: deque[tuple[Path, str, int]] = deque([(root, str(root), 0)])
        while pending:
            pending.extend(self._scan_directory(*pending.popleft(), max_depth))

    def _scan_directory(
        self, absolute_path: Path, real_path: str, depth: int, max_depth: int
    ) -> list[tuple[Path, str, int]]:
        """Report the models in one directory and return the subdirectories still to walk.

        `real_path` is the directory with links resolved. Only a subdirectory that is itself a link needs resolving;
        any other one is its parent's real path plus its name, which spares a `realpath` call per directory.
        """
        if self.should_stop is not None and self.should_stop():
            raise ModelSearchCancelled(f"model search of {self._directory} was cancelled")
        if depth > max_depth or not absolute_path.exists() or absolute_path.parent in self.models_found:
            return []
        if real_path in self._visited_dirs:
            return []
        self._visited_dirs.add(real_path)
        entries = os.scandir(absolute_path.as_posix())
        entries = [entry for entry in entries if not entry.name.startswith(".")]
        dirs = [entry for entry in entries if entry.is_dir()]
        file_names = [entry.name for entry in entries if entry.is_file()]
        if any(
            x in file_names
            for x in [
                "config.json",
                "model_index.json",
                "modular_model_index.json",
                "learned_embeds.bin",
                "pytorch_lora_weights.bin",
                "image_encoder.txt",
            ]
        ):
            try:
                self.model_found(absolute_path)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                self.logger.warning(str(e))
            return []

        for n in file_names:
            if n.endswith((".ckpt", ".bin", ".pth", ".safetensors", ".pt", ".gguf")):
                try:
                    self.model_found(absolute_path / n)
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    self.logger.warning(str(e))

        return [
            (
                absolute_path / d.name,
                os.path.realpath(d.path) if d.is_symlink() or d.is_junction() else os.path.join(real_path, d.name),
                depth + 1,
            )
            for d in dirs
        ]
