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

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from invokeai.backend.util.logging import InvokeAILogger

# The scan offers a folder holding any of these files as one model, whatever else is in it. Identification also
# spares folders holding the `.safetensors` twin of the LoRA file below (see `_SAFETENSORS_FOLDER_MARKERS` in the
# config factory), which search keeps treating as a single file; it refuses every other folder that matched no
# config class.
MODEL_FOLDER_MARKER_FILES = frozenset(
    {
        "config.json",
        "model_index.json",
        "modular_model_index.json",
        "learned_embeds.bin",
        "pytorch_lora_weights.bin",
        "image_encoder.txt",
    }
)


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


_WEIGHT_FILE_SUFFIXES = (".ckpt", ".bin", ".pth", ".safetensors", ".pt", ".gguf")
_PAIRED_ENCODER_SUBFOLDERS = (("text_encoder", "tokenizer"), ("text_encoder_2", "tokenizer_2"))
_TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json")


def _is_t5_encoder_config(config_path: Path) -> bool:
    try:
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
        class_name = config["_class_name"] if "_class_name" in config else config["architectures"][0]
    except Exception:  # Unreadable or not a model config: the walk carries on as for any other folder.
        return False
    return class_name == "T5EncoderModel"


def _is_paired_encoder_folder(path: Path, dir_names: set[str], file_names: list[str]) -> bool:
    """Whether `path` is a standalone text encoder download: an encoder and its tokenizer side by side.

    Such a folder has no marker file, but is one model: installing the encoder subfolder alone loses the
    tokenizer. Any other neighbour means the folder is something else (a models folder, a pipeline without
    its index) whose contents must still be offered one by one.
    """
    if any(name.endswith(_WEIGHT_FILE_SUFFIXES) for name in file_names):
        return False
    for encoder, tokenizer in _PAIRED_ENCODER_SUBFOLDERS:
        # Qwen2.5-VL also ships a `processor` folder.
        if {encoder, tokenizer} <= dir_names <= {encoder, tokenizer, "processor"}:
            # os.path.isfile, unlike Path.is_file, answers False instead of raising on an unreadable folder.
            config_path = path / encoder / "config.json"
            if not os.path.isfile(config_path):
                return False
            if not any(os.path.isfile(path / tokenizer / name) for name in _TOKENIZER_FILES):
                return False
            # `text_encoder_2` is also where SDXL keeps CLIP-G, which only identifies from the subfolder
            # itself. Of the encoders in that layout, only T5 identifies from the parent.
            return encoder != "text_encoder_2" or _is_t5_encoder_config(config_path)
    return False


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

    def search_started(self) -> None:
        self.models_found = set()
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
        self.search_completed()
        return self.models_found

    def _walk_directory(self, path: Path, max_depth: int = 20) -> None:
        """Recursively walk the directory tree, looking for models."""
        if self.should_stop is not None and self.should_stop():
            raise ModelSearchCancelled(f"model search of {self._directory} was cancelled")
        absolute_path = Path(path)
        if (
            len(absolute_path.parts) - len(self._directory.parts) > max_depth
            or not absolute_path.exists()
            or absolute_path.parent in self.models_found
        ):
            return
        entries = os.scandir(absolute_path.as_posix())
        entries = [entry for entry in entries if not entry.name.startswith(".")]
        dirs = [entry for entry in entries if entry.is_dir()]
        file_names = [entry.name for entry in entries if entry.is_file()]
        if MODEL_FOLDER_MARKER_FILES.intersection(file_names):
            try:
                self.model_found(absolute_path)
                return
            except KeyboardInterrupt:
                raise
            except Exception as e:
                self.logger.warning(str(e))
                return

        if _is_paired_encoder_folder(absolute_path, {d.name for d in dirs}, file_names):
            try:
                self.model_found(absolute_path)
            except Exception as e:
                self.logger.warning(str(e))
            return

        for n in file_names:
            if n.endswith(_WEIGHT_FILE_SUFFIXES):
                try:
                    self.model_found(absolute_path / n)
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    self.logger.warning(str(e))

        for d in dirs:
            self._walk_directory(absolute_path / d)
