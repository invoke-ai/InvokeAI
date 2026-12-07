"""Various utility functions needed by the loader and caching system."""

import json
import logging
import os
from collections.abc import Collection
from pathlib import Path
from typing import Optional

import onnxruntime as ort
import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from transformers import CLIPTokenizer, PreTrainedTokenizerBase, ProcessorMixin, T5Tokenizer

from invokeai.backend.image_util.depth_anything.depth_anything_pipeline import DepthAnythingPipeline
from invokeai.backend.image_util.grounding_dino.grounding_dino_pipeline import GroundingDinoPipeline
from invokeai.backend.image_util.segment_anything.segment_anything_pipeline import SegmentAnythingPipeline
from invokeai.backend.ip_adapter.ip_adapter import IPAdapter
from invokeai.backend.model_manager.taxonomy import AnyModel
from invokeai.backend.onnx.onnx_runtime import IAIOnnxRuntimeModel
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.spandrel_image_to_image_model import SpandrelImageToImageModel
from invokeai.backend.textual_inversion import TextualInversionModelRaw
from invokeai.backend.util.calc_tensor_size import calc_tensor_size

# Embedded FP16 Tekken decoding measured about 8x the recovered byte payload before parsing.
TOKENIZER_EMBEDDED_RUNTIME_MULTIPLIER = 8
TOKENIZER_RUNTIME_OVERHEAD_BYTES = 130 * 2**20
QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES = 220 * 2**20
_TOKENIZER_CONFIG_MAX_BYTES = 1 * 2**20
_TOKENIZER_CONFIG_FILENAME = "tokenizer_config.json"
_TOKENIZER_JSON_FILES = ("tokenizer.json", "tokenizer.json.gz")
_TOKENIZER_NATIVE_FILES = ("spiece.model", "tokenizer.model")
_TOKENIZER_TEKKEN_FILE = "tekken.json"
_DEFAULT_TOKENIZER_VOCABULARY_FILES = (
    "tokenizer.json",
    *_TOKENIZER_NATIVE_FILES,
    "vocab.json",
    "merges.txt",
    _TOKENIZER_TEKKEN_FILE,
)


def calc_model_size_by_data(logger: logging.Logger, model: AnyModel) -> int:
    """Get size of a model in memory in bytes."""
    # TODO(ryand): We should create a CacheableModel interface for all models, and move the size calculations down to
    # the models themselves.
    if isinstance(model, DiffusionPipeline):
        return _calc_pipeline_by_data(model)
    elif isinstance(model, torch.nn.Module):
        return calc_module_size(model)
    elif isinstance(model, IAIOnnxRuntimeModel):
        return _calc_onnx_model_by_data(model)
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
    mem_params = sum([calc_tensor_size(param) for param in model.parameters()])
    mem_bufs = sum([calc_tensor_size(buf) for buf in model.buffers()])
    return mem_params + mem_bufs


def _calc_onnx_model_by_data(model: IAIOnnxRuntimeModel) -> int:
    tensor_size = model.tensors.size() * 2  # The session doubles this
    mem = tensor_size  # in bytes
    return mem


def calc_model_size_by_fs(model_path: Path, subfolder: Optional[str] = None, variant: Optional[str] = None) -> int:
    """Estimate the size of a model on disk in bytes."""
    if model_path.is_file():
        return model_path.stat().st_size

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

    all_files = [f for f in model_path.iterdir() if (model_path / f).is_file()]

    fp16_files = {f for f in all_files if ".fp16." in f.name or ".fp16-" in f.name}
    bit8_files = {f for f in all_files if ".8bit." in f.name or ".8bit-" in f.name}
    other_files = set(all_files) - fp16_files - bit8_files

    if not variant:  # ModelRepoVariant.DEFAULT evaluates to empty string for compatability with HF
        files = other_files
    elif variant == "fp16":
        files = fp16_files
    elif variant == "8bit":
        files = bit8_files
    else:
        raise NotImplementedError(f"Unknown variant: {variant}")

    # try read from index if exists
    index_postfix = ".index.json"
    if variant is not None:
        index_postfix = f".index.{variant}.json"

    for file in files:
        if not file.name.endswith(index_postfix):
            continue
        try:
            with open(model_path / file, "r") as f:
                index_data = json.loads(f.read())
            return int(index_data["metadata"]["total_size"])
        except Exception:
            pass

    # calculate files size if there is no index file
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

        model_size = 0
        for model_file in model_files:
            file_stats = (model_path / model_file).stat()
            model_size += file_stats.st_size
        return model_size

    return 0  # scheduler/feature_extractor/tokenizer - models without loading to gpu


def calc_tokenizer_size_by_fs(
    model_path: Path,
    subfolder: Optional[str] = None,
    *,
    include_runtime_overhead: bool = False,
    runtime_overhead_bytes: int = TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    include_chat_template_json: bool = False,
    include_compressed_json: bool = False,
) -> int:
    """Size tokenizer assets on disk, with an optional estimate for cold construction.

    Enable `include_compressed_json` when the loader stages a gzip member as `tokenizer.json`.
    """
    if include_runtime_overhead:
        return calc_tokenizer_host_bytes_needed_by_fs(
            model_path,
            subfolder,
            runtime_overhead_bytes=runtime_overhead_bytes,
            vocabulary_names=(*_DEFAULT_TOKENIZER_VOCABULARY_FILES, "tokenizer.json.gz")
            if include_compressed_json
            else None,
            include_chat_template_json=include_chat_template_json,
            allow_external_vocabulary_symlinks=True,
        )
    path = model_path / subfolder if subfolder is not None else model_path
    if not path.is_dir():
        return 0
    tokenizer_names = {
        "tokenizer.json",
        "tokenizer.json.gz",
        "tokenizer.model",
        "spiece.model",
        "tekken.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.json",
        "vocab.json",
        "merges.txt",
    }
    files = [file for file in path.iterdir() if file.is_file() and file.name in tokenizer_names]
    return sum(file.stat().st_size for file in files)


def _read_tokenizer_config(
    path: Path, *, require_inspectable_files: bool = False
) -> tuple[dict[str, object] | None, bool, bool]:
    config_path = _safe_tokenizer_file(path, _TOKENIZER_CONFIG_FILENAME, allow_external_leaf_symlink=True)
    if config_path is None:
        if require_inspectable_files and (path / _TOKENIZER_CONFIG_FILENAME).is_symlink():
            raise ValueError(f"Cannot inspect linked {_TOKENIZER_CONFIG_FILENAME} in '{path}' as a regular file")
        return None, False, False
    try:
        with config_path.open("rb") as config_file:
            config_bytes = config_file.read(_TOKENIZER_CONFIG_MAX_BYTES + 1)
    except OSError as exc:
        if require_inspectable_files:
            raise ValueError(
                f"Cannot read {_TOKENIZER_CONFIG_FILENAME} in '{path}' before selecting the vocabulary"
            ) from exc
        return None, False, False
    if len(config_bytes) > _TOKENIZER_CONFIG_MAX_BYTES:
        # shortcut: oversized configs cannot safely resolve arbitrary fast-tokenizer paths; use direct/native files,
        # and replace this with a bounded metadata format if Transformers exposes one.
        return None, True, False
    try:
        config = json.loads(config_bytes)
    except (ValueError, RecursionError):
        return None, False, True
    if not isinstance(config, dict):
        return None, False, True
    # The optional Mistral probe requires a recognizable tokenizer config before trusting direct vocab files.
    malformed = "fast_tokenizer_files" not in config and "tokenizer_class" not in config
    return config, False, malformed


def _safe_tokenizer_file(path: Path, relative: str | Path, *, allow_external_leaf_symlink: bool = False) -> Path | None:
    """Resolve a tokenizer asset within its model directory or a supported symlink layout.

    Hugging Face snapshots symlink files to same-repository ``blobs/`` leaves. The callers that know a parser
    follows a fixed filename may also opt in to an external regular-file target for that direct leaf.
    """
    try:
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            return None
        root = path.resolve()
        candidate = root / relative_path
        resolved = candidate.resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            if not candidate.is_symlink() or not resolved.is_file():
                return None
            if allow_external_leaf_symlink and candidate.parent == root:
                return resolved
            for repo_root in (root, *root.parents):
                snapshots = repo_root / "snapshots"
                blobs = repo_root / "blobs"
                try:
                    snapshot_parts = candidate.relative_to(snapshots).parts
                    resolved.relative_to(blobs)
                except ValueError:
                    continue
                try:
                    # Keep the symlink target itself a direct blob leaf. A parent-directory alias can otherwise
                    # resolve into this repository's blobs while escaping the snapshot tree first.
                    lexical_target = Path(os.path.abspath(candidate.parent / candidate.readlink()))
                except (OSError, RuntimeError, ValueError):
                    continue
                if (
                    len(snapshot_parts) >= 2
                    and resolved.parent == blobs
                    and lexical_target.parent == blobs
                    and blobs.is_dir()
                ):
                    return resolved
            return None
        return resolved if resolved.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None


def _tokenizer_file(
    path: Path,
    filename: str | Path,
    *,
    allow_external_leaf_symlink: bool = False,
    require_inspectable_files: bool = False,
) -> Path | None:
    """Resolve a tokenizer file, refusing present files outside the selected path policy in strict mode."""
    resolved = _safe_tokenizer_file(path, filename, allow_external_leaf_symlink=allow_external_leaf_symlink)
    if resolved is not None or not require_inspectable_files:
        return resolved
    try:
        (path / filename).stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot inspect tokenizer file '{filename}' in '{path}'") from exc
    raise ValueError(f"Cannot account for tokenizer file '{filename}' in '{path}'")


def _safe_tokenizer_dir(path: Path, relative: str) -> Path | None:
    """Resolve one tokenizer directory without following a symlink outside its model directory."""
    try:
        root = path.resolve()
        candidate = (path / relative).resolve()
        candidate.relative_to(root)
        return candidate if candidate.is_dir() else None
    except (OSError, RuntimeError, ValueError):
        return None


def _selected_tokenizer_vocabulary_files(
    path: Path,
    vocabulary_names: Collection[str] | None = None,
    *,
    config_info: tuple[dict[str, object] | None, bool, bool] | None = None,
    allow_external_vocabulary_symlinks: bool = False,
    require_inspectable_files: bool = False,
    skip_invalid_fast_tokenizer_selection: bool = False,
) -> list[Path]:
    allowed = set(vocabulary_names or _DEFAULT_TOKENIZER_VOCABULARY_FILES)
    allow_json = "tokenizer.json" in allowed
    allow_tekken = _TOKENIZER_TEKKEN_FILE in allowed
    config, oversized_config, malformed_config = (
        config_info
        if config_info is not None
        else _read_tokenizer_config(path, require_inspectable_files=require_inspectable_files)
    )
    if oversized_config and require_inspectable_files:
        raise ValueError(
            f"Cannot estimate or validate tokenizer vocabulary selection because {_TOKENIZER_CONFIG_FILENAME} "
            f"exceeds the inspection limit of {_TOKENIZER_CONFIG_MAX_BYTES:,} bytes"
        )
    if malformed_config and skip_invalid_fast_tokenizer_selection:
        return []
    fast_tokenizer_files = config.get("fast_tokenizer_files") if config is not None else None
    selected_filename = None
    if (
        allow_json
        and isinstance(fast_tokenizer_files, list)
        and all(isinstance(file, str) for file in fast_tokenizer_files)
    ):
        from transformers.tokenization_utils_base import get_fast_tokenizer_file

        try:
            selected_filename = get_fast_tokenizer_file(fast_tokenizer_files)
        except ValueError:
            if skip_invalid_fast_tokenizer_selection:
                return []
        else:
            selected_file = _tokenizer_file(
                path,
                selected_filename,
                allow_external_leaf_symlink=allow_external_vocabulary_symlinks
                and selected_filename == "tokenizer.json",
                require_inspectable_files=require_inspectable_files,
            )
            if selected_file is not None:
                return [selected_file]
    allow_external_direct_json = allow_external_vocabulary_symlinks and not (
        config is not None and "fast_tokenizer_files" in config
    )

    direct_json_files = []
    for filename in _TOKENIZER_JSON_FILES:
        if filename not in allowed or (filename == "tokenizer.json" and selected_filename is not None):
            continue
        file = _tokenizer_file(
            path,
            filename,
            allow_external_leaf_symlink=(
                allow_external_direct_json if filename == "tokenizer.json" else allow_external_vocabulary_symlinks
            ),
            require_inspectable_files=require_inspectable_files,
        )
        if file is not None:
            if not oversized_config:
                return [file]
            direct_json_files.append(file)
    if oversized_config:
        versioned_files = [
            file
            for file in path.glob("tokenizer.*.json")
            if allow_json and _safe_tokenizer_file(path, file.relative_to(path)) is not None
        ]
        if versioned_files:
            direct_json_files.append(max(versioned_files, key=lambda file: file.stat().st_size))
        if direct_json_files:
            return direct_json_files

    candidates = []
    for filename in _TOKENIZER_NATIVE_FILES:
        if filename in allowed:
            tokenizer_file = _tokenizer_file(
                path,
                filename,
                allow_external_leaf_symlink=allow_external_vocabulary_symlinks,
                require_inspectable_files=require_inspectable_files,
            )
            if tokenizer_file is not None:
                candidates.append([tokenizer_file])
    if {"vocab.json", "merges.txt"} <= allowed:
        bpe_files = [
            file
            for filename in ("vocab.json", "merges.txt")
            if (
                file := _tokenizer_file(
                    path,
                    filename,
                    allow_external_leaf_symlink=allow_external_vocabulary_symlinks,
                    require_inspectable_files=require_inspectable_files,
                )
            )
            is not None
        ]
        if len(bpe_files) == 2:
            candidates.append(bpe_files)
    if not candidates and allow_tekken:
        tekken_file = _tokenizer_file(
            path,
            _TOKENIZER_TEKKEN_FILE,
            allow_external_leaf_symlink=allow_external_vocabulary_symlinks,
            require_inspectable_files=require_inspectable_files,
        )
        if tekken_file is not None:
            candidates.append([tekken_file])
    if candidates:
        return max(candidates, key=lambda files: sum(file.stat().st_size for file in files))
    # A missing versioned file may still leave a direct JSON to size, after checking the parser's native fallbacks.
    if selected_filename is not None and selected_filename != "tokenizer.json":
        canonical_json = _safe_tokenizer_file(path, "tokenizer.json")
        if canonical_json is not None:
            return [canonical_json]
    return []


def _tokenizer_metadata_files(
    path: Path,
    config: dict[str, object] | None,
    *,
    include_chat_template_json: bool = False,
    require_inspectable_files: bool = False,
) -> list[Path]:
    # `chat_template.json` belongs to processor loading in the installed Transformers release. Tokenizer parsing
    # consumes the Jinja forms below instead.
    names = [_TOKENIZER_CONFIG_FILENAME, "chat_template.jinja"]
    if include_chat_template_json:
        names.append("chat_template.json")
    if config is None or "added_tokens_decoder" not in config:
        names.extend(("special_tokens_map.json", "added_tokens.json"))
    files = [
        file
        for filename in names
        if (
            file := _tokenizer_file(
                path, filename, allow_external_leaf_symlink=True, require_inspectable_files=require_inspectable_files
            )
        )
        is not None
    ]
    templates = _safe_tokenizer_dir(path, "additional_chat_templates")
    if templates is not None:
        files.extend(
            file
            for candidate in templates.glob("*.jinja")
            if (
                file := _tokenizer_file(
                    path,
                    Path("additional_chat_templates") / candidate.name,
                    require_inspectable_files=require_inspectable_files,
                )
            )
            is not None
        )
    elif require_inspectable_files and (path / "additional_chat_templates").is_dir():
        raise ValueError(f"Cannot account for tokenizer directory 'additional_chat_templates' in '{path}'")
    return files


def calc_tokenizer_host_bytes_needed_by_fs(
    model_path: Path,
    subfolder: Optional[str] = None,
    *,
    runtime_overhead_bytes: int = TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    vocabulary_names: Collection[str] | None = None,
    include_chat_template_json: bool = False,
    allow_external_vocabulary_symlinks: bool = False,
    require_inspectable_files: bool = False,
    skip_invalid_fast_tokenizer_selection: bool = False,
) -> int:
    """Estimate host bytes for a cold local tokenizer construction, including its selected vocabulary."""
    path = model_path / subfolder if subfolder is not None else model_path
    if not path.is_dir():
        return 0
    config_info = _read_tokenizer_config(path, require_inspectable_files=require_inspectable_files)
    vocabulary_files = _selected_tokenizer_vocabulary_files(
        path,
        vocabulary_names,
        config_info=config_info,
        allow_external_vocabulary_symlinks=allow_external_vocabulary_symlinks,
        require_inspectable_files=require_inspectable_files,
        skip_invalid_fast_tokenizer_selection=skip_invalid_fast_tokenizer_selection,
    )
    if not vocabulary_files:
        return 0
    metadata_files = _tokenizer_metadata_files(
        path,
        config_info[0],
        include_chat_template_json=include_chat_template_json,
        require_inspectable_files=require_inspectable_files,
    )
    files = {file.resolve() for file in (*metadata_files, *vocabulary_files)}
    return sum(file.stat().st_size for file in files) + runtime_overhead_bytes


def validate_local_t5_tokenizer_vocabulary(path: Path) -> None:
    """Reject unsafe selected T5 vocabularies and configs too large to inspect safely."""
    _selected_tokenizer_vocabulary_files(
        path,
        ("tokenizer.json", "spiece.model"),
        allow_external_vocabulary_symlinks=True,
        require_inspectable_files=True,
    )
