"""Various utility functions needed by the loader and caching system."""

import json
import logging
import os
import re
import stat
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Optional

import onnxruntime as ort
import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from transformers import CLIPTokenizer, PreTrainedTokenizerBase, ProcessorMixin, T5Tokenizer

from invokeai.app.util.path_safety import is_contained_filename
from invokeai.app.util.transfer.shard_index import validate_shard_index_weight_map
from invokeai.backend.image_util.depth_anything.depth_anything_pipeline import DepthAnythingPipeline
from invokeai.backend.image_util.grounding_dino.grounding_dino_pipeline import GroundingDinoPipeline
from invokeai.backend.image_util.segment_anything.segment_anything_2_pipeline import SegmentAnything2Pipeline
from invokeai.backend.image_util.segment_anything.segment_anything_pipeline import SegmentAnythingPipeline
from invokeai.backend.ip_adapter.ip_adapter import IPAdapter
from invokeai.backend.model_manager.taxonomy import AnyModel
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor
from invokeai.backend.spandrel_image_to_image_model import SpandrelImageToImageModel
from invokeai.backend.textual_inversion import TextualInversionModelRaw
from invokeai.backend.util.calc_tensor_size import calc_tensor_size
from invokeai.backend.util.ram import reraise_allocation_failure

# Cold construction peaks above baseline: Qwen3 119 MiB, Qwen3.5 213 MiB, Gemma-3 307 MiB.
# Allowance excludes on-disk tokenizer/processor files, which are charged separately.
TOKENIZER_RUNTIME_OVERHEAD_BYTES = 130 * 2**20
QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES = 220 * 2**20
GEMMA_TOKENIZER_RUNTIME_OVERHEAD_BYTES = 330 * 2**20
# DeepBeepMeep/LTX-2 1798f80b: cold Gemma4 parser peak 437.62 MiB over baseline,
# including 30.70 MiB of files. Generic TextLLM parses the same assets at 436.79 MiB.
GEMMA4_TOKENIZER_RUNTIME_OVERHEAD_BYTES = 450 * 2**20
# Matched without regard to case: on a file system that folds it, the parser opens these under any spelling.
_VOCABULARY_FILENAMES = {
    "tokenizer.json",
    "tokenizer.json.gz",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "tiktoken.model",
    "tekken.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
}
_TOKENIZER_CONFIG_FILENAMES = {
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
    "chat_template.jinja",
    "config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "feature_extractor_config.json",
}

# The pattern Transformers' get_fast_tokenizer_file applies, with search(), to the names a config lists.
_VERSIONED_TOKENIZER_PATTERN = re.compile(r"tokenizer\.(.*)\.json")


def is_fast_vocabulary_name(name: str) -> bool:
    """Whether Transformers can pick a file of this name as a tokenizer's fast vocabulary."""
    return name == "tokenizer.json" or _VERSIONED_TOKENIZER_PATTERN.search(name) is not None


def _is_vocabulary_name(name: str) -> bool:
    name = name.casefold()
    return name in _VOCABULARY_FILENAMES or is_fast_vocabulary_name(name)


class TensorlessAdapter:
    """Marks a tokenizer wrapper that is no `PreTrainedTokenizerBase` and, like one, holds no tensors."""


# Types that hold no tensors: `calc_model_size_by_data` records next to nothing for them.
TENSORLESS_MODEL_TYPES = (SchedulerMixin, PreTrainedTokenizerBase, ProcessorMixin, TensorlessAdapter)


def calc_model_size_by_data(logger: logging.Logger, model: AnyModel) -> int:
    """Get size of a model in memory in bytes."""
    # TODO(ryand): We should create a CacheableModel interface for all models, and move the size calculations down to
    # the models themselves.
    if isinstance(model, DiffusionPipeline):
        return _calc_pipeline_by_data(model)
    elif isinstance(model, torch.nn.Module):
        return calc_module_size(model)
    elif isinstance(model, dict):
        return held_tensor_bytes(_checkpoint_tensors(model))
    elif isinstance(model, SchedulerMixin):
        return 0
    elif isinstance(model, CLIPTokenizer):
        # TODO(ryand): Accurately calculate the tokenizer's size. It's small enough that it shouldn't matter for now.
        return 0
    elif isinstance(
        model,
        (
            TextualInversionModelRaw,
            IPAdapter,
            ModelPatchRaw,
            SpandrelImageToImageModel,
            GroundingDinoPipeline,
            SegmentAnythingPipeline,
            SegmentAnything2Pipeline,
            DepthAnythingPipeline,
        ),
    ):
        return model.calc_size()
    elif isinstance(model, ort.InferenceSession):
        if model._model_bytes is not None:
            # If the model is already loaded, return the size of the model bytes
            return len(model._model_bytes)
        elif model._model_path is not None:
            # If the model is not loaded, return the size of the model path
            return calc_model_size_by_fs(Path(model._model_path))
        else:
            # If neither is available, return 0
            return 0
    elif isinstance(
        model,
        T5Tokenizer,
    ):
        # HACK(ryand): len(model) just returns the vocabulary size, so this is blatantly wrong. It should be small
        # relative to the text encoder that it's used with, so shouldn't matter too much, but we should fix this at some
        # point.
        return len(model)
    elif isinstance(model, PreTrainedTokenizerBase):
        # Catch-all for other tokenizer types (e.g., Qwen2Tokenizer, Qwen3Tokenizer).
        # Tokenizers are small relative to models, so returning 0 is acceptable.
        return 0
    elif isinstance(model, TensorlessAdapter):
        return 0
    elif isinstance(model, ProcessorMixin):
        # Multimodal processors (e.g. Qwen3VLProcessor, loaded as the MiniMax H3 Processor
        # submodel) bundle a tokenizer with image/video preprocessor configs - a few MB of
        # non-tensor state, so 0 is acceptable like the tokenizers above.
        return 0
    else:
        # TODO(ryand): Promote this from a log to an exception once we are confident that we are handling all of the
        # supported model types.
        logger.warning(
            f"Failed to calculate model size for unexpected model type: {type(model)}. The model will be treated as "
            "having size 0."
        )
        return 0


def _checkpoint_tensors(checkpoint: dict) -> Iterator[torch.Tensor]:
    """Walk raw checkpoint containers once, including repeated or cyclic metadata."""
    pending: list[object] = [checkpoint]
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (dict, list, tuple)) and id(value) not in seen:
            seen.add(id(value))
            pending.extend(value.values() if isinstance(value, dict) else value)


def held_tensor_bytes(tensors: Iterable[torch.Tensor | None]) -> int:
    """Live backing storage, including quantized payloads and storage retained by tensor views."""
    seen: set[torch.UntypedStorage] = set()
    total = 0
    for tensor in tensors:
        if tensor is None:
            continue
        if isinstance(tensor, SDNQTensor):
            payloads = tensor.storage_tensors()
        elif isinstance(tensor, GGMLTensor):
            payloads = (tensor.quantized_data,)
        elif tensor.is_sparse:
            # COO public accessors require coalescing, which would allocate and change the stored size.
            payloads = (tensor._indices(), tensor._values())
        elif tensor.layout in (torch.sparse_csr, torch.sparse_bsr):
            payloads = (tensor.crow_indices(), tensor.col_indices(), tensor.values())
        elif tensor.layout in (torch.sparse_csc, torch.sparse_bsc):
            payloads = (tensor.ccol_indices(), tensor.row_indices(), tensor.values())
        else:
            payloads = (tensor,)
        for payload in payloads:
            if payload.is_meta:
                continue
            storage = payload.untyped_storage()
            if storage not in seen:
                seen.add(storage)
                total += storage.nbytes()
    return total


def _calc_pipeline_by_data(pipeline: DiffusionPipeline) -> int:
    res = 0
    assert hasattr(pipeline, "components")
    for submodel_key in pipeline.components.keys():
        submodel = getattr(pipeline, submodel_key)
        if submodel is not None and isinstance(submodel, torch.nn.Module):
            res += calc_module_size(submodel)
    return res


def calc_module_size(model: torch.nn.Module) -> int:
    """Calculate the size (in bytes) of a torch.nn.Module."""
    parameters = list(model.parameters())
    buffers = list(model.buffers())
    mem_params = sum(calc_tensor_size(param) for param in parameters)
    mem_bufs = sum(calc_tensor_size(buf) for buf in buffers)

    # Bitsandbytes Params4bit keeps the NF4 quantization state outside registered parameters and
    # buffers. Module.to() moves these tensors with the packed weight, so integrated-device
    # admission must include their live storage. Walk nested state for double quantization; don't
    # use as_dict(packed=True), which creates a serialized metadata tensor that is not live state.
    counted_tensor_ids = {id(tensor) for tensor in (*parameters, *buffers)}
    quant_state_bytes = 0
    quant_states: list[object] = [getattr(parameter, "quant_state", None) for parameter in parameters]
    seen_state_ids: set[int] = set()
    while quant_states:
        quant_state = quant_states.pop()
        if quant_state is None or id(quant_state) in seen_state_ids:
            continue
        seen_state_ids.add(id(quant_state))
        for name in ("absmax", "code", "offset"):
            tensor = getattr(quant_state, name, None)
            if isinstance(tensor, torch.Tensor) and id(tensor) not in counted_tensor_ids:
                counted_tensor_ids.add(id(tensor))
                quant_state_bytes += calc_tensor_size(tensor)
        quant_states.append(getattr(quant_state, "state2", None))

    # LLM.int8 row scales (SCB) live on the parameter. CB usually views the packed weight, but
    # can also own storage. Charge each extra storage once, including aliases of registered buffers.
    int8_storages = {
        sidecar.untyped_storage()
        for param in parameters
        for name in ("CB", "SCB")
        if isinstance(sidecar := getattr(param, name, None), torch.Tensor)
    }
    if int8_storages:
        for tensor in (*parameters, *buffers):
            try:
                int8_storages.discard(tensor.untyped_storage())
            except (NotImplementedError, RuntimeError):
                # Sparse and storage-less tensor subclasses cannot share an int8 storage.
                continue
        quant_state_bytes += sum(storage.nbytes() for storage in int8_storages)
    return mem_params + mem_bufs + quant_state_bytes


_MAX_INDEX_JSON_BYTES = 1 * 1024 * 1024


def _select_indexed_model_files(
    model_files: list[Path],
    files: set[Path],
    file_format: tuple[str, ...],
) -> Optional[list[Path]]:
    """Use a bounded shard index solely to select which on-disk files belong to the model.

    `metadata.total_size` is never read or trusted; only filenames in `weight_map` that match
    already-discovered weight files in `model_files` are selected. Allocation failures propagate
    instead of being swallowed.
    """
    index_files = [
        f for f in files if f.name.endswith(".json") and any(f"{ext}.index." in f.name for ext in file_format)
    ]
    if len(index_files) != 1:
        return None
    index_file = index_files[0]

    try:
        index_size = index_file.stat().st_size
    except OSError as e:
        reraise_allocation_failure(e)
        return None

    if index_size <= 0 or index_size > _MAX_INDEX_JSON_BYTES:
        return None

    try:
        with open(index_file, "rb") as f:
            raw = f.read(_MAX_INDEX_JSON_BYTES + 1)
    except OSError as e:
        reraise_allocation_failure(e)
        return None

    if len(raw) > _MAX_INDEX_JSON_BYTES:
        return None

    try:
        index_data = json.loads(raw)
        weight_map = validate_shard_index_weight_map(index_file, index_data, is_contained_filename)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError, ValueError, TypeError):
        return None

    model_files_by_name = {f.name: f for f in model_files}
    selected: list[Path] = []
    seen: set[str] = set()
    for shard_name in weight_map.values():
        if not isinstance(shard_name, str) or shard_name not in model_files_by_name:
            return None
        if shard_name not in seen:
            seen.add(shard_name)
            selected.append(model_files_by_name[shard_name])
    return selected


def calc_model_size_by_fs(model_path: Path, subfolder: Optional[str] = None, variant: Optional[str] = None) -> int:
    """Estimate the size of a model on disk in bytes from on-disk weight file sizes.

    When a single shard index within the size bound is present for the selected format and variant,
    its `weight_map` is used only to pick which files to stat (avoiding double-counting repos that
    ship duplicate weight copies) without ever trusting `metadata.total_size`.
    """
    try:
        if model_path.is_file():
            return model_path.stat().st_size
    except OSError as e:
        reraise_allocation_failure(e)
        raise

    if subfolder is not None:
        subfolder_path = model_path / subfolder
        if subfolder_path.exists():
            model_path = subfolder_path
        elif (model_path / "config.json").is_file() and not (model_path / "model_index.json").is_file():
            # Standalone single-component install: the loader reads the weights directly from the model
            # root (a flat `config.json` + weights folder), not from a `<subfolder>/` dir — e.g. a
            # mix-and-match Qwen3-VL / Z-Image Qwen3 / Wan T5 encoder, or a flat Wan VAE. Estimate from
            # the root so the cache reserves the right amount before the cold load; otherwise it
            # under-reserves to 0 and evicts nothing, spiking transient RAM (the transformer stays
            # resident while the encoder is constructed). A real diffusers pipeline that merely lacks
            # this subfolder (e.g. an undownloaded safety_checker) still has `model_index.json` at the
            # root, so it keeps returning 0 below.
            pass  # keep model_path at the root
        else:
            return 0

    # this can happen when, for example, the safety checker is not downloaded.
    if not model_path.exists():
        return 0

    try:
        all_files = [f for f in model_path.iterdir() if (model_path / f).is_file()]
    except OSError as e:
        reraise_allocation_failure(e)
        raise

    fp16_files = {f for f in all_files if ".fp16." in f.name or ".fp16-" in f.name}
    bit8_files = {f for f in all_files if ".8bit." in f.name or ".8bit-" in f.name}
    other_files = set(all_files) - fp16_files - bit8_files

    if variant == "fp16":
        files = fp16_files
    elif variant == "8bit":
        files = bit8_files
    else:
        files = other_files

    # Sum weight files on disk without reading shard index JSON before memory admission.
    formats = [
        (".safetensors",),  # safetensors
        (".bin",),  # torch
        (".onnx", ".pb"),  # onnx
        (".msgpack",),  # flax
        (".ckpt",),  # tf
        (".h5",),  # tf2
        (".gguf",),  # gguf quantized
    ]

    for file_format in formats:
        model_files = [f for f in files if f.suffix in file_format]
        if len(model_files) == 0:
            continue

        selected_files = _select_indexed_model_files(model_files, files, file_format) or model_files
        model_size = 0
        for model_file in selected_files:
            try:
                file_stats = (model_path / model_file).stat()
            except OSError as e:
                reraise_allocation_failure(e)
                raise
            model_size += file_stats.st_size
        return model_size

    return 0  # scheduler/feature_extractor/tokenizer - models without loading to gpu


def iter_tokenizer_assets(directory: Path, pattern: str) -> Iterator[Path]:
    """Probe an optional directory without letting Path.glob suppress ENOMEM."""
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if fnmatch(entry.name, pattern):
                    yield Path(entry.path)
    except OSError as e:
        reraise_allocation_failure(e)


def iter_vocabulary_files(directory: Path) -> Iterator[Path]:
    """Every file below a tokenizer folder, at any depth and in any spelling, that can be its vocabulary.

    For loaders whose load decision follows a path in tokenizer_config.json, which can name a vocabulary anywhere.
    Links to folders are not followed. A vocabulary the config names outside the folder, or behind such a link, is read
    by the parser but not found here, so sizing does not charge its bytes.
    """
    pending = [directory]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        if not entry.is_junction():
                            pending.append(Path(entry.path))
                    elif _is_vocabulary_name(entry.name):
                        yield Path(entry.path)
        except OSError as e:
            reraise_allocation_failure(e)


def calc_tokenizer_size_by_fs(
    model_path: Path,
    subfolder: Optional[str] = None,
    *,
    runtime_overhead_bytes: int = 0,
    search_subfolders: bool = False,
) -> int:
    """Sum known tokenizer/processor files without reading or validating their contents.

    The loader owns vocabulary selection; count alternate known files conservatively rather than
    reproducing the parser's selection rules. Add the family's measured allowance on cold admission.
    `search_subfolders` also counts every vocabulary `iter_vocabulary_files` finds.
    """
    path = model_path / subfolder if subfolder is not None else model_path
    try:
        files = [
            file
            for file in path.iterdir()
            if file.name.casefold() in _TOKENIZER_CONFIG_FILENAMES or _is_vocabulary_name(file.name)
        ]
    except OSError as e:
        reraise_allocation_failure(e)
        return runtime_overhead_bytes
    if search_subfolders:
        files = list({*files, *iter_vocabulary_files(path)})
    files.extend(iter_tokenizer_assets(path / "additional_chat_templates", "*.jinja"))
    size = runtime_overhead_bytes
    for file in files:
        try:
            info = file.stat()
            if stat.S_ISREG(info.st_mode):
                size += info.st_size
        except OSError as e:
            reraise_allocation_failure(e)
            # Missing/stale files are the parser's concern, not an admission failure.
            continue
    return size


@dataclass(frozen=True)
class TokenizerSizing:
    """Directory assets and the family's extra host bytes for cold construction.

    No directory means no file bytes (a warm shared tokenizer, or an embedded vocabulary
    with a host-only allowance). An empty or missing directory still incurs its allowance.
    """

    directory: Path | None
    cold_overhead_bytes: int
    search_subfolders: bool = False

    def estimates(self, *, include_host: bool) -> tuple[int, int | None]:
        size_fs = 0
        if self.directory is not None:
            size_fs = calc_tokenizer_size_by_fs(self.directory, search_subfolders=self.search_subfolders)
        return size_fs, size_fs + self.cold_overhead_bytes if include_host else None
