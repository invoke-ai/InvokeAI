"""Various utility functions needed by the loader and caching system."""

import json
import logging
import os
import stat
from collections.abc import Collection
from pathlib import Path
from typing import NamedTuple, Optional

import onnxruntime as ort
import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from transformers import CLIPTokenizer, PreTrainedTokenizerBase, ProcessorMixin, T5Tokenizer
from transformers.utils import PROCESSOR_NAME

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
_TOKENIZER_NATIVE_FILES = ("spiece.model", "tokenizer.model", "sentencepiece.bpe.model", "vocab.txt")
_TOKENIZER_TEKKEN_FILE = "tekken.json"
_UNKNOWN_PROCESSOR = object()
_PROCESSOR_CONFIG_FILES = (PROCESSOR_NAME, "preprocessor_config.json", "video_preprocessor_config.json")
# A 72 MiB Qwen Image processor config peaked near 288 MiB on parse; two extra source-sized copies leave margin.
_PROCESSOR_CONFIG_PARSE_OVERLAP_COPIES = 2
# Conservative for the pinned Qwen3-VL processor parser, not a universal upper bound.
QWEN3VL_PROCESSOR_PARSE_OVERLAP_COPIES = 15
T5_TOKENIZER_VOCABULARY_FILES = ("tokenizer.json", "spiece.model")
HF_TOKENIZER_VOCABULARY_FILES = ("tokenizer.json", *_TOKENIZER_NATIVE_FILES, "vocab.json", "merges.txt")
_DEFAULT_TOKENIZER_VOCABULARY_FILES = (*HF_TOKENIZER_VOCABULARY_FILES, _TOKENIZER_TEKKEN_FILE)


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


def _auto_tokenizer_vocabulary_names(
    path: Path,
    model_type: str | None,
    config: dict[str, object] | None,
    model_config: dict[str, object] | None,
) -> tuple[str, ...] | None:
    """Match the pinned AutoTokenizer's local Tekken dispatch instead of assuming model type alone."""
    if not (path / _TOKENIZER_TEKKEN_FILE).is_file():
        return None

    from transformers.models.auto.tokenization_auto import (
        MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS,
        TOKENIZER_MAPPING_NAMES,
    )
    from transformers.utils import is_mistral_common_available

    registered_class = TOKENIZER_MAPPING_NAMES.get(model_type)
    tokenizer_class = config.get("tokenizer_class") if config is not None else None
    model_tokenizer_class = model_config.get("tokenizer_class") if model_config is not None else None
    hub_class = tokenizer_class or model_tokenizer_class
    if tokenizer_class is None:
        tokenizer_class = model_tokenizer_class or registered_class

    auto_map = config.get("auto_map") if config is not None else None
    tokenizer_auto_map = auto_map.get("AutoTokenizer") if isinstance(auto_map, dict) else auto_map
    model_name = model_config.get("model_name") if model_config is not None else None
    # AutoTokenizer only reconciles mismatched Hub and registered classes when no AutoTokenizer auto_map is present.
    if (
        tokenizer_auto_map is None
        and registered_class is not None
        and isinstance(hub_class, str)
        and registered_class.removesuffix("Fast") != hub_class.removesuffix("Fast")
    ):
        if registered_class == "MistralCommonBackend":
            tokenizer_class = registered_class
        elif (
            registered_class.removesuffix("Fast") in {"TokenizersBackend", "PythonBackend", "PreTrainedTokenizerFast"}
            or model_type in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS
            or (isinstance(model_name, str) and model_name in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS)
        ):
            return None
        else:
            tokenizer_class = hub_class
    if (
        isinstance(tokenizer_class, str)
        and tokenizer_class.removesuffix("Fast") == "MistralCommonBackend"
        and is_mistral_common_available()
    ):
        return (_TOKENIZER_TEKKEN_FILE,)
    return None


def calc_tokenizer_size_by_fs(
    model_path: Path,
    subfolder: Optional[str] = None,
    *,
    include_runtime_overhead: bool = False,
    runtime_overhead_bytes: int = TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    include_chat_template_json: bool = False,
    include_processor_config: bool = False,
    include_model_config: bool = False,
    include_compressed_json: bool = False,
    model_type: str | None = None,
    vocabulary_names: Collection[str] | None = None,
    infer_auto_tokenizer_vocabulary: bool = False,
    auto_tokenizer_model_config: dict[str, object] | None = None,
    allow_tokenizer_file_override: bool = False,
    allow_vocab_file_override: bool = False,
) -> int:
    """Size tokenizer assets on disk, with an optional estimate for cold construction.

    `vocabulary_names` limits parser-selected vocabularies when estimating cold construction or a versioned layout.
    Enable `include_compressed_json` when the loader stages a gzip member as `tokenizer.json`.
    Enable `include_model_config` for AutoTokenizer/AutoProcessor dispatch that reads `config.json`.
    """
    if include_runtime_overhead:
        if include_compressed_json:
            vocabulary_names = (*(vocabulary_names or _DEFAULT_TOKENIZER_VOCABULARY_FILES), "tokenizer.json.gz")
        return calc_tokenizer_host_bytes_needed_by_fs(
            model_path,
            subfolder,
            runtime_overhead_bytes=runtime_overhead_bytes,
            vocabulary_names=vocabulary_names,
            infer_auto_tokenizer_vocabulary=infer_auto_tokenizer_vocabulary,
            auto_tokenizer_model_config=auto_tokenizer_model_config,
            include_chat_template_json=include_chat_template_json,
            include_processor_config=include_processor_config,
            include_model_config=include_model_config,
            allow_external_vocabulary_symlinks=True,
            model_type=model_type,
            allow_tokenizer_file_override=allow_tokenizer_file_override,
            allow_vocab_file_override=allow_vocab_file_override,
        )
    path = model_path / subfolder if subfolder is not None else model_path
    if not path.is_dir():
        return 0
    config_info = (
        _read_tokenizer_config(path)
        if infer_auto_tokenizer_vocabulary or allow_tokenizer_file_override or allow_vocab_file_override
        else None
    )
    config = config_info[0] if config_info else None
    if infer_auto_tokenizer_vocabulary:
        vocabulary_names = _auto_tokenizer_vocabulary_names(path, model_type, config, auto_tokenizer_model_config)
    versioned = config is not None and "fast_tokenizer_files" in config
    layout = _tokenizer_parser_layout(path, vocabulary_names, config, model_type, include_processor_config)
    tokenizer_names = {*_DEFAULT_TOKENIZER_VOCABULARY_FILES, "tokenizer.json.gz"}
    selected_files: list[Path] = []
    if versioned or vocabulary_names == (_TOKENIZER_TEKKEN_FILE,):
        selected_files = _tokenizer_metadata_files(
            path,
            config,
            include_chat_template_json=include_chat_template_json or include_processor_config,
            include_model_config=include_model_config,
            layout=layout,
            require_inspectable_files=True,
        )
    else:
        tokenizer_names.update(
            (
                _TOKENIZER_CONFIG_FILENAME,
                "special_tokens_map.json",
                "added_tokens.json",
                "chat_template.json",
                *layout.processor_names,
            )
        )
    if include_model_config:
        tokenizer_names.add("config.json")
    if layout.compare_tekken_alternative or (
        config is not None
        and (
            versioned
            or (allow_vocab_file_override and any(config.get(key) is not None for key in ("vocab_file", "merges_file")))
            or (layout.uses_tekken_only and allow_tokenizer_file_override and config.get("tokenizer_file") is not None)
        )
    ):
        selected_files.extend(
            _selected_tokenizer_vocabulary_files(
                path,
                layout.vocabulary_names
                if versioned or layout.uses_tekken_only or vocabulary_names == T5_TOKENIZER_VOCABULARY_FILES
                else None,
                config_info=config_info,
                tekken_alternative_metadata=selected_files if layout.compare_tekken_alternative else None,
                allow_tokenizer_file_override=allow_tokenizer_file_override,
                allow_vocab_file_override=allow_vocab_file_override,
                model_type=model_type,
                allow_external_vocabulary_symlinks=True,
                require_inspectable_files=True,
            )
        )
        tokenizer_names.difference_update(_DEFAULT_TOKENIZER_VOCABULARY_FILES, ("tokenizer.json.gz",))
    elif allow_tokenizer_file_override and (override_file := _tokenizer_file_override(path, config)) is not None:
        selected_files.append(override_file)
    files = (
        [file for file in path.iterdir() if file.name in tokenizer_names and file.is_file()] if tokenizer_names else []
    )
    if selected_files or include_model_config:
        return sum(file.stat().st_size for file in {file.resolve() for file in (*files, *selected_files)})
    return sum(file.stat().st_size for file in files)


def validated_fast_tokenizer_files(path: Path, config: dict[str, object]) -> list[str] | None:
    """Transformers iterates the field directly, including the keys of a JSON object."""
    if "fast_tokenizer_files" not in config:
        return None
    files = config["fast_tokenizer_files"]
    if not isinstance(files, list) or not all(isinstance(file, str) for file in files):
        raise ValueError(f"fast_tokenizer_files in '{path}' must be a list of strings")
    return files


def _read_tokenizer_config(
    path: Path, *, require_inspectable_files: bool = False
) -> tuple[dict[str, object] | None, bool, bool]:
    config_path = resolve_local_tokenizer_file(path, _TOKENIZER_CONFIG_FILENAME, allow_external_leaf_symlink=True)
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
        config = json.loads(config_bytes.decode("utf-8"))
    except (ValueError, RecursionError):
        return None, False, True
    if not isinstance(config, dict):
        return None, False, True
    validated_fast_tokenizer_files(path, config)
    return config, False, False


def _resolve_local_tokenizer_path(
    path: Path, relative: str | Path, *, allow_external_leaf_symlink: bool = False
) -> Path | None:
    """Resolve a tokenizer path within its model directory or a supported symlink layout.

    A missing in-model path is valid: some loaders fall back when an optional file is absent.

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
            if not candidate.is_symlink() or candidate.parent.resolve() != candidate.parent:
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
                    if os.name == "nt" and str(lexical_target).startswith("\\\\?\\"):
                        # Windows readlink uses the extended-length spelling for absolute links; resolve
                        # returns the ordinary spelling. Normalize the spelling without resolving any aliases.
                        target = str(lexical_target)[4:]
                        if target.upper().startswith("UNC\\"):
                            target = "\\\\" + target[4:]
                        ordinary_target = Path(target)
                        if ordinary_target.is_absolute():
                            lexical_target = ordinary_target
                except (OSError, RuntimeError, ValueError):
                    continue
                if (
                    len(snapshot_parts) >= 2
                    and resolved.parent == blobs
                    and lexical_target == resolved
                    and blobs.is_dir()
                ):
                    return resolved
            return None
        return resolved
    except (OSError, RuntimeError, ValueError):
        return None


def resolve_local_tokenizer_file(
    path: Path, relative: str | Path, *, allow_external_leaf_symlink: bool = False, allow_missing: bool = False
) -> Path | None:
    """Check containment before inspecting the selected file. Optional files may be absent in fallback layouts."""
    file = _resolve_local_tokenizer_path(path, relative, allow_external_leaf_symlink=allow_external_leaf_symlink)
    if file is None:
        return None
    try:
        return file if stat.S_ISREG(file.stat().st_mode) else None
    except (FileNotFoundError, NotADirectoryError):
        return file if allow_missing else None
    except OSError:
        return None


def resolve_local_fast_tokenizer_file(
    tokenizer_path: Path, config: dict[str, object], *, allow_external_canonical_symlink: bool = False
) -> Path:
    filename = "tokenizer.json"
    fast_files = validated_fast_tokenizer_files(tokenizer_path, config)
    if fast_files is not None:
        from transformers.tokenization_utils_base import get_fast_tokenizer_file

        filename = get_fast_tokenizer_file(fast_files)
    selected = resolve_local_tokenizer_file(
        tokenizer_path,
        filename,
        allow_missing=True,
        allow_external_leaf_symlink=allow_external_canonical_symlink and filename == "tokenizer.json",
    )
    if selected is None:
        raise ValueError(f"Cannot use fast tokenizer file '{filename}' in '{tokenizer_path}'")
    return selected


def _tokenizer_file(
    path: Path,
    filename: str | Path,
    *,
    allow_external_leaf_symlink: bool = False,
    require_inspectable_files: bool = False,
) -> Path | None:
    """Resolve a tokenizer file, refusing present files outside the selected path policy in strict mode."""
    resolved = resolve_local_tokenizer_file(path, filename, allow_external_leaf_symlink=allow_external_leaf_symlink)
    if resolved is not None or not require_inspectable_files:
        return resolved
    try:
        (path / filename).stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot inspect tokenizer file '{filename}' in '{path}'") from exc
    raise ValueError(f"Cannot account for tokenizer file '{filename}' in '{path}'")


def _tokenizer_file_override(
    path: Path,
    config: dict[str, object] | None,
    *,
    field: str = "tokenizer_file",
    require_inspectable_files: bool = False,
) -> Path | None:
    """Resolve a configured filename inside the model directory, including same-repository snapshot links."""
    override = config.get(field) if config is not None else None
    if not isinstance(override, str):
        if field in {"vocab_file", "merges_file"} and override is not None:
            raise ValueError(f"Expected a filename for the {field} override in '{path}'")
        return None
    candidate = Path(override)
    if candidate.is_absolute():
        for root in (path.absolute(), path.resolve()):
            if candidate.is_relative_to(root):
                candidate = candidate.relative_to(root)
                break
    resolved = resolve_local_tokenizer_file(path, candidate)
    if resolved is not None:
        # Transformers selects SentencePiece conversion by the vocab_file suffix. Snapshot blobs lose that suffix.
        return path.absolute() / candidate if field == "vocab_file" else resolved
    if require_inspectable_files:
        raise ValueError(f"Cannot inspect {field} override '{override}' in '{path}'")
    return None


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
    tekken_alternative_metadata: Collection[Path] | None = None,
    allow_external_vocabulary_symlinks: bool = False,
    require_inspectable_files: bool = False,
    skip_invalid_fast_tokenizer_selection: bool = False,
    allow_tokenizer_file_override: bool = False,
    allow_vocab_file_override: bool = False,
    model_type: str | None = None,
) -> list[Path]:
    allowed = set(
        HF_TOKENIZER_VOCABULARY_FILES
        if tekken_alternative_metadata is not None
        else vocabulary_names or _DEFAULT_TOKENIZER_VOCABULARY_FILES
    )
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
    if malformed_config and allow_vocab_file_override:
        raise ValueError(f"Cannot inspect malformed {_TOKENIZER_CONFIG_FILENAME} in '{path}'")
    if allowed == {_TOKENIZER_TEKKEN_FILE}:
        # MistralCommonBackend uses the local Tekken file and rejects HF tokenizer override kwargs.
        allow_tokenizer_file_override = allow_vocab_file_override = False
    override_file = (
        _tokenizer_file_override(path, config, require_inspectable_files=require_inspectable_files)
        if allow_tokenizer_file_override
        else None
    )

    native_file = (
        _tokenizer_file_override(path, config, field="vocab_file", require_inspectable_files=True)
        if allow_vocab_file_override
        else None
    )

    merges_override = (
        _tokenizer_file_override(path, config, field="merges_file", require_inspectable_files=True)
        if allow_vocab_file_override
        else None
    )

    def include_override(files: list[Path], *, auto_tokenizer_json: bool = False) -> list[Path]:
        if override_file is not None:
            if (config is None or "added_tokens_decoder" not in config) and auto_tokenizer_json:
                files = [override_file, *files]
            else:
                files = [override_file]
        if tekken_alternative_metadata is not None:
            tekken_file = _tokenizer_file(
                path,
                _TOKENIZER_TEKKEN_FILE,
                allow_external_leaf_symlink=allow_external_vocabulary_symlinks,
                require_inspectable_files=require_inspectable_files,
            )
            if tekken_file is not None:
                metadata_files = {file.resolve() for file in tekken_alternative_metadata}
                # Compare complete parser-read sets: metadata can alias either vocabulary's resolved file.
                tekken_files = metadata_files | {tekken_file.resolve()}
                fast_files = metadata_files | {file.resolve() for file in files}
                if sum(file.stat().st_size for file in tekken_files) > sum(file.stat().st_size for file in fast_files):
                    return [tekken_file]
        return files

    fast_tokenizer_files = config.get("fast_tokenizer_files") if config is not None else None
    selected_filename = None
    if allow_json and isinstance(fast_tokenizer_files, list):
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
                return include_override([selected_file], auto_tokenizer_json=True)
    allow_external_direct_json = allow_external_vocabulary_symlinks and not (
        config is not None and "fast_tokenizer_files" in config
    )

    direct_json_files = []
    direct_json_contains_tokenizer_json = False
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
                return include_override([file], auto_tokenizer_json=filename == "tokenizer.json")
            direct_json_files.append(file)
            direct_json_contains_tokenizer_json |= filename == "tokenizer.json"
    if oversized_config:
        versioned_files = [
            file
            for file in path.glob("tokenizer.*.json")
            if allow_json and resolve_local_tokenizer_file(path, file.relative_to(path)) is not None
        ]
        if versioned_files:
            direct_json_files.append(max(versioned_files, key=lambda file: file.stat().st_size))
            direct_json_contains_tokenizer_json = True
        if direct_json_files:
            return include_override(
                direct_json_files,
                auto_tokenizer_json=direct_json_contains_tokenizer_json,
            )

    if (native_file is not None or merges_override is not None) and allowed.intersection(_TOKENIZER_NATIVE_FILES):
        from transformers.models.auto.tokenization_auto import TOKENIZER_MAPPING_NAMES, tokenizer_class_from_name

        if vocabulary_names == T5_TOKENIZER_VOCABULARY_FILES:
            # The fixed T5 parser reads SentencePiece regardless of AutoTokenizer dispatch metadata.
            declared_files = {"vocab_file": "spiece.model"}
        else:
            class_name = config.get("tokenizer_class") if config else None
            if not isinstance(class_name, str):
                class_name = TOKENIZER_MAPPING_NAMES.get(model_type)
            tokenizer_class = tokenizer_class_from_name(class_name) if class_name else None
            declared_files = (
                tokenizer_class.vocab_files_names
                if tokenizer_class
                else {"vocab_file": "vocab.json", "merges_file": "merges.txt"}
            )
        if native_file is None and "vocab_file" in declared_files:
            native_file = _tokenizer_file(
                path,
                declared_files["vocab_file"],
                allow_external_leaf_symlink=allow_external_vocabulary_symlinks,
                require_inspectable_files=require_inspectable_files,
            )
        if native_file is not None and (native_file.suffix == ".model" or native_file.name == _TOKENIZER_TEKKEN_FILE):
            return include_override([native_file])
        native_files = (
            [native_file] if native_file is not None and not (config and isinstance(config.get("vocab"), dict)) else []
        )
        if (not config or config.get("merges") is None) and "merges_file" in declared_files:
            # Explicit config kwargs survive Transformers' default filename resolution.
            merges = merges_override or _tokenizer_file(
                path,
                declared_files["merges_file"],
                allow_external_leaf_symlink=allow_external_vocabulary_symlinks,
                require_inspectable_files=require_inspectable_files,
            )
            if merges is not None:
                native_files.append(merges)
        return include_override(native_files)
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
        return include_override(max(candidates, key=lambda files: sum(file.stat().st_size for file in files)))
    # A missing versioned file may still leave a direct JSON to size, after checking the parser's native fallbacks.
    if selected_filename is not None and selected_filename != "tokenizer.json":
        canonical_json = resolve_local_tokenizer_file(path, "tokenizer.json")
        if canonical_json is not None:
            return include_override([canonical_json], auto_tokenizer_json=True)
    return include_override([])


def _processor_metadata(file: Path | None, *, for_construction: bool = False) -> dict[str, object] | None:
    if file is None:
        return {}
    try:
        if for_construction:
            # Construction runs after admission has priced the conservative processor parse peak.
            with file.open("r", encoding="utf-8") as reader:
                obj = json.load(reader)
        else:
            with file.open("rb") as reader:
                raw = reader.read(_TOKENIZER_CONFIG_MAX_BYTES + 1)
            if len(raw) > _TOKENIZER_CONFIG_MAX_BYTES:
                return None
            obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError, RecursionError):
        return None


def _processor_config_layout(
    path: Path, *, model_type: str | None = None, for_construction: bool = False
) -> tuple[set[str], dict[str, object] | None]:
    """Return selected processor filenames together with their dispatch metadata."""
    processor_file = resolve_local_tokenizer_file(path, PROCESSOR_NAME, allow_external_leaf_symlink=True)
    split_names = {name for name in _PROCESSOR_CONFIG_FILES[1:] if (path / name).is_file()}
    if processor_file is None:
        return split_names, {}
    names = {PROCESSOR_NAME}
    processor_config = _processor_metadata(processor_file, for_construction=for_construction)
    if processor_config is None:
        return names | split_names, None
    processor_class = processor_config.get("processor_class")
    if not isinstance(processor_class, str) and model_type is None:
        config = _processor_metadata(
            resolve_local_tokenizer_file(path, "config.json"), for_construction=for_construction
        )
        model_type = config.get("model_type") if config else None
    if processor_class is None and model_type == "gemma4":
        processor_class = "Gemma4Processor"
    if (
        processor_class == "Gemma4Processor"
        and processor_config.get("feature_extractor", processor_config.get("audio_processor")) is None
    ):
        names.add("preprocessor_config.json")
    if processor_config.get("image_processor") is None:
        names.add("preprocessor_config.json")
    if processor_config.get("video_processor") is None:
        names.add(
            "video_preprocessor_config.json"
            if (path / "video_preprocessor_config.json").is_file()
            else "preprocessor_config.json"
        )
    return names, processor_config


def _auto_processor_class(
    path: Path,
    processor_config: dict[str, object] | None,
    tokenizer_config: dict[str, object] | None,
    model_type: str | None,
    *,
    for_construction: bool = False,
) -> object:
    """Match AutoProcessor's class lookup across merged, split, tokenizer, and model metadata."""
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES

    if processor_config is None:
        # The dispatch declaration could be anywhere in an oversized primary config.
        return _UNKNOWN_PROCESSOR
    processor_class = processor_config.get("processor_class")
    fallback_class = None
    if processor_class is None:
        for name, key in (
            ("preprocessor_config.json", "image_processor"),
            ("video_preprocessor_config.json", "video_processor"),
        ):
            split_file = resolve_local_tokenizer_file(path, name, allow_external_leaf_symlink=True)
            if split_file is None:
                continue
            split = processor_config.get(key)
            if not isinstance(split, dict):
                split = _processor_metadata(split_file, for_construction=for_construction)
            if split is None:
                return _UNKNOWN_PROCESSOR
            processor_class = split.get("processor_class")
            break
    if processor_class is None and tokenizer_config:
        processor_class = tokenizer_config.get("processor_class")
    if processor_class is None:
        model_config = _processor_metadata(
            resolve_local_tokenizer_file(path, "config.json"), for_construction=for_construction
        )
        if model_config is None:
            return _UNKNOWN_PROCESSOR
        configured_type = model_type or model_config.get("model_type")
        if isinstance(configured_type, str):
            fallback_class = PROCESSOR_MAPPING_NAMES.get(configured_type)
        processor_class = model_config.get("processor_class")
        if processor_class is None:
            processor_class = fallback_class
    if (
        processor_class is not None
        and processor_class != "MistralCommonBackend"
        and processor_class not in PROCESSOR_MAPPING_NAMES.values()
    ):
        # After admission, resolve the class as AutoProcessor does. Only its final model-config probe
        # populated a config for the model-type fallback; earlier unresolved declarations fall through to AutoTokenizer.
        if for_construction and isinstance(processor_class, str):
            from transformers.models.auto.processing_auto import processor_class_from_name

            return processor_class if processor_class_from_name(processor_class) is not None else fallback_class
        return _UNKNOWN_PROCESSOR
    return processor_class


class _TokenizerParserLayout(NamedTuple):
    vocabulary_names: Collection[str] | None
    processor_names: set[str]
    processor_class: object
    reads_legacy_sidecars: bool
    reads_templates: bool

    @property
    def uses_tekken_only(self) -> bool:
        return self.vocabulary_names == (_TOKENIZER_TEKKEN_FILE,) and not self.compare_tekken_alternative

    @property
    def compare_tekken_alternative(self) -> bool:
        # Unresolved processor dispatch may instantiate the fast backend instead of AutoTokenizer.
        return self.vocabulary_names == (_TOKENIZER_TEKKEN_FILE,) and self.processor_class is _UNKNOWN_PROCESSOR


def _tokenizer_parser_layout(
    path: Path,
    vocabulary_names: Collection[str] | None,
    config: dict[str, object] | None,
    model_type: str | None,
    include_processor_config: bool,
    *,
    need_processor_overlap: bool = False,
    for_construction: bool = False,
) -> _TokenizerParserLayout:
    tekken = vocabulary_names == (_TOKENIZER_TEKKEN_FILE,)
    names, processor_config = (
        _processor_config_layout(path, model_type=model_type, for_construction=for_construction)
        if include_processor_config
        else (set(), {})
    )
    processor_class = (
        _auto_processor_class(path, processor_config, config, model_type, for_construction=for_construction)
        if include_processor_config and (tekken or (need_processor_overlap and names))
        else None
    )
    # Transformers' PixtralProcessor explicitly constructs TokenizersBackend rather than using AutoTokenizer.
    if tekken and processor_class == "PixtralProcessor":
        vocabulary_names = None
        tekken = False
    # AutoProcessor can read templates during processor_config.json discovery even if it later falls back.
    reads_templates = not tekken or processor_class is not None or PROCESSOR_NAME in names
    return _TokenizerParserLayout(
        vocabulary_names, names, processor_class, not tekken or processor_class is _UNKNOWN_PROCESSOR, reads_templates
    )


def _tokenizer_metadata_files(
    path: Path,
    config: dict[str, object] | None,
    *,
    include_chat_template_json: bool = False,
    include_model_config: bool = False,
    layout: _TokenizerParserLayout,
    require_inspectable_files: bool = False,
) -> list[Path]:
    # `chat_template.json` belongs to processor loading in the installed Transformers release. Tokenizer parsing
    # consumes the Jinja forms below instead.
    names = [_TOKENIZER_CONFIG_FILENAME, *layout.processor_names]
    if include_model_config:
        names.append("config.json")
    if layout.reads_templates:
        names.append("chat_template.jinja")
    if include_chat_template_json and layout.reads_templates:
        names.append("chat_template.json")
    if layout.reads_legacy_sidecars and (config is None or "added_tokens_decoder" not in config):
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
    if not layout.reads_templates:
        return files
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
    infer_auto_tokenizer_vocabulary: bool = False,
    auto_tokenizer_model_config: dict[str, object] | None = None,
    include_chat_template_json: bool = False,
    chat_template_json_parse_overlap_copies: int = 0,
    include_processor_config: bool = False,
    include_model_config: bool = False,
    include_processor_config_parse_overlap: bool = True,
    processor_config_parse_overlap_copies: int | None = _PROCESSOR_CONFIG_PARSE_OVERLAP_COPIES,
    model_type: str | None = None,
    allow_inline_vocabulary: bool = False,
    allow_external_vocabulary_symlinks: bool = False,
    require_inspectable_files: bool = False,
    skip_invalid_fast_tokenizer_selection: bool = False,
    allow_tokenizer_file_override: bool = False,
    allow_vocab_file_override: bool = False,
) -> int:
    """Estimate host bytes for a cold local tokenizer construction, including its selected vocabulary."""
    path = model_path / subfolder if subfolder is not None else model_path
    if not path.is_dir():
        return 0
    config_info = _read_tokenizer_config(path, require_inspectable_files=require_inspectable_files)
    config = config_info[0]
    if infer_auto_tokenizer_vocabulary:
        vocabulary_names = _auto_tokenizer_vocabulary_names(path, model_type, config, auto_tokenizer_model_config)
    layout = _tokenizer_parser_layout(
        path,
        vocabulary_names,
        config,
        model_type,
        include_processor_config,
        need_processor_overlap=processor_config_parse_overlap_copies is None,
    )
    metadata_files = _tokenizer_metadata_files(
        path,
        config,
        include_chat_template_json=include_chat_template_json,
        include_model_config=include_model_config,
        layout=layout,
        require_inspectable_files=require_inspectable_files,
    )
    vocabulary_files = _selected_tokenizer_vocabulary_files(
        path,
        layout.vocabulary_names,
        config_info=config_info,
        tekken_alternative_metadata=metadata_files if layout.compare_tekken_alternative else None,
        allow_external_vocabulary_symlinks=allow_external_vocabulary_symlinks,
        require_inspectable_files=require_inspectable_files,
        skip_invalid_fast_tokenizer_selection=skip_invalid_fast_tokenizer_selection,
        allow_tokenizer_file_override=allow_tokenizer_file_override,
        allow_vocab_file_override=allow_vocab_file_override,
        model_type=model_type,
    )
    has_inline_vocabulary = allow_inline_vocabulary and config is not None and isinstance(config.get("vocab"), dict)
    has_assets_to_size = bool(vocabulary_files) or has_inline_vocabulary or include_processor_config
    if not has_assets_to_size and not require_inspectable_files and not include_model_config:
        return 0
    if processor_config_parse_overlap_copies is None:
        from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES

        processor_config_parse_overlap_copies = (
            _PROCESSOR_CONFIG_PARSE_OVERLAP_COPIES
            if isinstance(layout.processor_class, str)
            and layout.processor_class != "Qwen3VLProcessor"
            and layout.processor_class in PROCESSOR_MAPPING_NAMES.values()
            else QWEN3VL_PROCESSOR_PARSE_OVERLAP_COPIES
        )
    # Even a probe without a local vocabulary can read templates before falling through.
    if not has_assets_to_size:
        model_config = (
            _tokenizer_file(
                path,
                "config.json",
                allow_external_leaf_symlink=True,
                require_inspectable_files=require_inspectable_files,
            )
            if include_model_config
            else None
        )
        return model_config.stat().st_size if model_config is not None else 0
    files = {file.resolve() for file in (*metadata_files, *vocabulary_files)}
    processor_config_files: set[Path] = set()
    if include_processor_config and include_processor_config_parse_overlap and processor_config_parse_overlap_copies:
        processor_config_files = {
            file.resolve()
            for name in _PROCESSOR_CONFIG_FILES
            if (
                file := _tokenizer_file(
                    path,
                    name,
                    allow_external_leaf_symlink=True,
                    require_inspectable_files=require_inspectable_files,
                )
            )
            is not None
            and file.resolve() in files
        }
    processor_parse_overlap = processor_config_parse_overlap_copies * sum(
        file.stat().st_size for file in processor_config_files
    )
    chat_template_file = (
        _tokenizer_file(
            path,
            "chat_template.json",
            allow_external_leaf_symlink=True,
            require_inspectable_files=require_inspectable_files,
        )
        if layout.reads_templates and include_chat_template_json and chat_template_json_parse_overlap_copies
        else None
    )
    chat_template_parse_overlap = (
        chat_template_json_parse_overlap_copies * chat_template_file.stat().st_size
        if chat_template_file is not None
        else 0
    )
    return (
        sum(file.stat().st_size for file in files)
        + runtime_overhead_bytes
        + processor_parse_overlap
        + chat_template_parse_overlap
        if files
        else 0
    )


def validate_local_t5_tokenizer_vocabulary(
    path: Path, *, allow_tokenizer_file_override: bool = False, allow_vocab_file_override: bool = False
) -> Path | None:
    """Reject unsafe selected T5 vocabularies and configs too large to inspect safely."""
    config_info = _read_tokenizer_config(path, require_inspectable_files=True)
    _selected_tokenizer_vocabulary_files(
        path,
        T5_TOKENIZER_VOCABULARY_FILES,
        config_info=config_info,
        allow_external_vocabulary_symlinks=True,
        require_inspectable_files=True,
        allow_tokenizer_file_override=allow_tokenizer_file_override,
        allow_vocab_file_override=allow_vocab_file_override,
    )
    if allow_tokenizer_file_override:
        return _tokenizer_file_override(path, config_info[0], require_inspectable_files=True)
    return None


def read_bounded_tokenizer_config(
    path: Path, *, reject_malformed: bool = True, reject_oversized: bool = False
) -> dict[str, object] | None:
    """Read local tokenizer metadata. None denotes an oversized file. An absent file has no settings."""
    config, oversized, malformed = _read_tokenizer_config(path, require_inspectable_files=True)
    if malformed and reject_malformed:
        raise ValueError(f"Cannot inspect malformed {_TOKENIZER_CONFIG_FILENAME} in '{path}'")
    if oversized:
        if reject_oversized:
            raise ValueError(
                f"Cannot estimate tokenizer host demand because {_TOKENIZER_CONFIG_FILENAME} exceeds the "
                f"inspection limit of {_TOKENIZER_CONFIG_MAX_BYTES:,} bytes"
            )
        return None
    return config or {}


def read_tokenizer_config_for_construction(
    path: Path, *, reject_malformed: bool = False, allow_external_canonical_symlink: bool = False
) -> tuple[dict[str, object], Path | None]:
    """Read parser metadata and validate its selected fast file, including oversized post-admission configs."""
    config = read_bounded_tokenizer_config(path, reject_malformed=reject_malformed)
    if config is None:
        from transformers.models.auto.tokenization_auto import get_tokenizer_config

        try:
            config = get_tokenizer_config(path, local_files_only=True)
        except (ValueError, TypeError, RecursionError) as exc:
            if reject_malformed:
                raise ValueError(f"Cannot inspect malformed {_TOKENIZER_CONFIG_FILENAME} in '{path}'") from exc
            raise
    selected = (
        resolve_local_fast_tokenizer_file(
            path, config, allow_external_canonical_symlink=allow_external_canonical_symlink
        )
        if "fast_tokenizer_files" in config
        else None
    )
    return config, selected


def validate_local_tokenizer_file_override(path: Path, config: dict[str, object] | None = None) -> Path | None:
    """Validate a parser override. Pre-admission callers supply their bounded metadata."""
    if config is None:
        config, _ = read_tokenizer_config_for_construction(path, allow_external_canonical_symlink=True)
    return _tokenizer_file_override(path, config, require_inspectable_files=True)


def resolve_local_tokenizer_file_overrides(path: Path, config: dict[str, object] | None = None) -> dict[str, str]:
    """Validate configured parser filenames and pass their model-relative absolute paths."""
    if config is None:
        config, _ = read_tokenizer_config_for_construction(path, allow_external_canonical_symlink=True)
    return {
        field: str(file)
        for field in ("tokenizer_file", "vocab_file", "merges_file")
        if (file := _tokenizer_file_override(path, config, field=field, require_inspectable_files=True)) is not None
    }


def local_text_llm_tokenizer_file_overrides(
    path: Path,
    *,
    infer_auto_tokenizer_vocabulary: bool = False,
    auto_tokenizer_model_config: dict[str, object] | None = None,
    model_type: str | None = None,
    include_processor_config: bool = False,
) -> dict[str, str]:
    """Pass model-relative config paths to compatible Transformers parsers."""
    config, _ = read_tokenizer_config_for_construction(
        path, reject_malformed=True, allow_external_canonical_symlink=True
    )
    override_fields = ("tokenizer_file", "vocab_file", "merges_file")
    if not any(config.get(field) is not None for field in override_fields):
        return {}
    vocabulary_names = None
    if infer_auto_tokenizer_vocabulary and (path / _TOKENIZER_TEKKEN_FILE).is_file():
        if auto_tokenizer_model_config is None:
            # The ordinary load path permits oversized model metadata after make_room.
            auto_tokenizer_model_config = _processor_metadata(path / "config.json", for_construction=True)
            configured_type = auto_tokenizer_model_config.get("model_type") if auto_tokenizer_model_config else None
            if isinstance(configured_type, str):
                model_type = configured_type
        vocabulary_names = _auto_tokenizer_vocabulary_names(path, model_type, config, auto_tokenizer_model_config)
    if (
        vocabulary_names == (_TOKENIZER_TEKKEN_FILE,)
        and _tokenizer_parser_layout(
            path, vocabulary_names, config, model_type, include_processor_config, for_construction=True
        ).uses_tekken_only
    ):
        return {}
    return resolve_local_tokenizer_file_overrides(path, config)
