import copy
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional, TypeAlias

import safetensors.torch
import torch
from gguf import GGUFValueType
from picklescan.scanner import scan_file_path
from safetensors import SafetensorError, safe_open

from invokeai.app.services.config.config_default import get_config
from invokeai.app.util.path_safety import is_contained_filename
from invokeai.app.util.transfer.shard_index import validate_shard_index_weight_map
from invokeai.backend.model_hash.model_hash import HASHING_ALGORITHMS, ModelHash
from invokeai.backend.model_manager.taxonomy import ModelRepoVariant
from invokeai.backend.patches.lora_conversions.peft_adapter_utils import normalize_peft_adapter_names
from invokeai.backend.quantization.gguf.loaders import WrappedGGUFReader, gguf_reader_state_dict
from invokeai.backend.quantization.sdnq.loaders import sdnq_sd_loader
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.silence_warnings import SilenceWarnings

StateDict: TypeAlias = dict[str | int, Any]  # When are the keys int?
_CacheKey: TypeAlias = Path | str

logger = InvokeAILogger.get_logger()

_SAFETENSORS_MAX_HEADER_LENGTH = 100_000_000


SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E4M3FNUZ": torch.float8_e4m3fnuz,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
    "U16": torch.uint16,
    "I16": torch.int16,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "U32": torch.uint32,
    "I32": torch.int32,
    "F32": torch.float32,
    "U64": torch.uint64,
    "I64": torch.int64,
    "F64": torch.float64,
    "C64": torch.complex64,
}
"""safetensors dtype names mapped to their torch equivalents: every dtype `safetensors.torch` reads but F4, because the
single-file loaders read through the header, and a missing name fails a file `load_file` loads -- at generation, since
identification falls back to the full load and installs it. The sub-byte formats (F4, F6_E2M3, F6_E3M2) are absent:
their header shapes count 4- and 6-bit elements, which no torch dtype stores one per element. `load_file` reads F4 as
`float4_e2m1fn_x2` with the last dimension halved; no loader casts such a tensor, so it is refused here by name."""

# MXFP8 exponent grids, which loaders refuse by name (`fp8_scaled.reject_undecoded_mx_scale`), so they have to get as
# far as that check. Guarded like `fp8_scaled._MX_SCALE_DTYPES`: older torch builds lack the dtype.
if hasattr(torch, "float8_e8m0fnu"):
    SAFETENSORS_DTYPES["F8_E8M0"] = torch.float8_e8m0fnu


def read_safetensors_header(path: Path, *, max_header_bytes: int | None = None) -> dict[str, Any]:
    """Read a safetensors file's JSON header: dtype, shape and data offsets per tensor key, without `__metadata__`.

    If provided, max_header_bytes caps the read before allocating the header buffer.

    Raises:
        OSError: The file could not be read.
        ValueError: The file is not safetensors: its header length, JSON or tensor entries are not a safetensors
            header's. The one error for every way a file can fail that, so callers need not guess which. Entry
            offsets are not checked against the file's size; see `safetensors_payload_bytes` before sizing from them.
    """
    not_safetensors = f"{path} is not a safetensors file"
    with open(path, "rb") as f:
        header_length = int.from_bytes(f.read(8), "little")
        if max_header_bytes is not None and header_length > max_header_bytes:
            raise ValueError(f"{not_safetensors}: its header exceeds {max_header_bytes} bytes")
        # Any 8 bytes decode to a length; for a file that is not safetensors that length is garbage, and reading it
        # would try to allocate it.
        if header_length > _SAFETENSORS_MAX_HEADER_LENGTH:
            raise ValueError(f"{not_safetensors}: its header length exceeds the 100000000-byte limit")
        file_size = os.fstat(f.fileno()).st_size
        if header_length > file_size - 8:
            raise ValueError(f"{not_safetensors}: its header length exceeds the file size")
        try:
            header = json.loads(f.read(header_length))
        except ValueError as e:  # JSONDecodeError and UnicodeDecodeError
            raise ValueError(f"{not_safetensors}: its header is not valid JSON ({e})") from e

    if not isinstance(header, dict):
        raise ValueError(f"{not_safetensors}: its header is not a JSON object")
    header.pop("__metadata__", None)
    for key, entry in header.items():
        if not (
            isinstance(entry, dict)
            and isinstance(entry.get("dtype"), str)
            and isinstance(entry.get("shape"), list)
            and isinstance(entry.get("data_offsets"), list)
            and len(entry["data_offsets"]) == 2
        ):
            raise ValueError(f"{not_safetensors}: its header entry '{key}' is not a tensor's dtype, shape and offsets")
    return header


def read_shard_index_weight_map(index_path: Path) -> dict[str, str]:
    """Read a sharded checkpoint's index (``*.index.json``) and return its tensor-to-shard mapping.

    The index is a file on disk like any other, so the shard names in it are untrusted. A name is a path relative to
    the model folder, which is how transformers reads it, so a subfolder (``weights/model-00001.safetensors``) is
    fine; an absolute, drive-qualified or ``..`` name would read outside the folder and is refused. The check is
    textual (each component of the name, parsed as a Windows path so ``\\`` and drive shapes split on posix too,
    passes `is_contained_filename`): nothing is resolved, because links inside the folder are the folder's own
    business, and a HuggingFace cache snapshot links every shard to ``../../blobs/...``. Callers join the names onto
    the folder they load from. It does not check that the shards exist.

    Raises:
        OSError: The file could not be read.
        ValueError: The file is not a JSON object with a non-empty shard mapping of str -> relative path in the folder.
    """
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except ValueError as e:  # JSONDecodeError and UnicodeDecodeError
        raise ValueError(f"{index_path} is not valid JSON ({e})") from e
    return validate_shard_index_weight_map(index_path, index, is_contained_filename)


def safetensors_payload_bytes(path: Path, entries: Mapping[str, Any]) -> int:
    """Total payload bytes of header entries from `read_safetensors_header`, checking their offsets against the file.

    Identification reads only dtypes and shapes, so `read_safetensors_header` deliberately leaves offsets unchecked:
    a header-only fixture declares data it never wrote and must still identify. Code that sizes an allocation from
    `data_offsets` cannot afford that: an offset past the end of the file poisons the RAM estimate made before the
    read. Those callers come through here instead, and it raises the same ValueError as a file that is not
    safetensors.
    """
    with open(path, "rb") as f:
        header_length = int.from_bytes(f.read(8), "little")
        payload_size = os.fstat(f.fileno()).st_size - 8 - header_length
    total = 0
    for key, entry in entries.items():
        start, end = entry["data_offsets"]
        if (
            any(not isinstance(offset, int) or isinstance(offset, bool) for offset in (start, end))
            or start < 0
            or end < start
            or end > payload_size
        ):
            raise ValueError(f"{path} is not a safetensors file: its tensor entry '{key}' has invalid data offsets")
        total += end - start
    return total


def safetensors_meta_state_dict(path: Path) -> StateDict:
    """Build a state dict of `meta` tensors from a safetensors file's header.

    Identification only ever reads keys, shapes and dtypes off a state dict - never tensor data - so loading
    the tensors costs the model's full size in RAM for every probe and buys nothing. The header is a few KB at
    the front of the file, and `meta` tensors carry the shape and dtype without any storage behind them. A loader
    uses it the same way, to decide which tensors to read and how much RAM they need before reading any.

    Raises:
        OSError: The file could not be read.
        ValueError: The header could not be parsed, or names a dtype with no entry in `SAFETENSORS_DTYPES`.
            Identification falls back to loading the file for real.
    """
    header = read_safetensors_header(path)
    state_dict: StateDict = {}
    for key, info in header.items():
        dtype = SAFETENSORS_DTYPES.get(info["dtype"])
        if dtype is None:
            raise ValueError(f"{path.name} stores '{key}' as {info['dtype']}, a dtype this build cannot read.")
        state_dict[key] = torch.empty(info["shape"], dtype=dtype, device="meta")
    return state_dict


def unwrap_state_dict(checkpoint: dict[Any, Any]) -> StateDict:
    """A checkpoint's weights: training checkpoints nest them under `state_dict`.

    Identification reads its state dicts through this (`ModelOnDisk.load_state_dict`). A loader that reads a pickle
    itself unwraps through it too, so it loads the weights identification accepted.
    """
    return checkpoint.get("state_dict", checkpoint)


def diffusers_lora_weight_file(folder: Path) -> Path | None:
    """The weights that LoRA identification and loading read from a Diffusers folder."""
    for suffix in ("safetensors", "bin"):
        weights = folder / f"pytorch_lora_weights.{suffix}"
        if weights.is_file():
            return weights
    return None


def _is_sdnq_safetensors(path: Path) -> bool:
    """Check if a safetensors file contains SDNQ-quantized weights by checking for weight+scale pairs."""
    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for key in keys:
                if key.endswith(".weight"):
                    base = key[:-7]
                    if f"{base}.scale" in keys:
                        return True
    except Exception:
        pass
    return False


def _cache_key(path: Path) -> _CacheKey:
    # WindowsPath folds case, but GGUF dispatch distinguishes ".gguf" from ".GGUF".
    return os.fspath(path) if path.suffix.lower() == ".gguf" else path


class ModelOnDisk:
    """A utility class representing a model stored on disk."""

    def __init__(self, path: Path, hash_algo: HASHING_ALGORITHMS = "blake3_single"):
        self.path = path
        if self.path.suffix in {".safetensors", ".bin", ".pt", ".ckpt"}:
            self.name = path.stem
        else:
            self.name = path.name
        self.hash_algo = hash_algo
        # Having a cache helps users of ModelOnDisk (i.e. configs) to save state
        # This prevents redundant computations during matching and parsing
        self._state_dict_cache: dict[_CacheKey, Any] = {}
        self._metadata_cache: dict[_CacheKey, Any] = {}
        self._metadata_errors: dict[_CacheKey, str] = {}
        self._gguf_duplicate_header_errors: dict[_CacheKey, str] = {}
        self._gguf_state_errors: dict[_CacheKey, str] = {}
        # For `header_state_dict`, which tells a file that cannot be read from one that does not parse.
        self._gguf_os_errors: dict[_CacheKey, OSError] = {}

    def hash(self) -> str:
        return ModelHash(algorithm=self.hash_algo).hash(self.path)

    def size(self) -> int:
        if self.path.is_file():
            return self.path.stat().st_size
        return sum(file.stat().st_size for file in self.path.rglob("*"))

    def weight_files(self) -> set[Path]:
        if self.path.is_file():
            return {self.path}
        extensions = {".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".gguf"}
        return {f for f in self.path.rglob("*") if f.suffix in extensions and f.is_file()}

    def _cache_gguf_header(self, path: Path) -> None:
        """Extract scalar metadata and meta tensors from a reader local to this call."""
        key = _cache_key(path)
        try:
            wrapper = WrappedGGUFReader(path)
            with wrapper as reader:
                if wrapper.duplicate_header_error is not None:
                    self._gguf_duplicate_header_errors[key] = wrapper.duplicate_header_error

                try:
                    with SilenceWarnings():
                        state_dict = gguf_reader_state_dict(reader, compute_dtype=torch.float32)
                        self._state_dict_cache[key] = normalize_peft_adapter_names(unwrap_state_dict(state_dict))
                except Exception as e:
                    # A tensor-shape error belongs to the candidate probing the state dict.
                    self._gguf_state_errors[key] = str(e)

                # Scalar decoding can fail even when the tensor headers are usable.
                metadata = {
                    name: field.contents()
                    for name, field in reader.fields.items()
                    if field.types and field.types[0] != GGUFValueType.ARRAY
                }
        except Exception as e:
            metadata = {}
            # Keep only the message so the error never retains the reader through traceback frames.
            self._metadata_errors[key] = f"{type(e).__name__}: {e}"
            if isinstance(e, OSError):
                self._gguf_os_errors[key] = copy.copy(e)  # a copy has no traceback

        self._metadata_cache[key] = metadata

    def gguf_duplicate_header_error(self) -> str | None:
        """Return the strict reader error if metadata() required the duplicate-header retry."""
        return self._gguf_duplicate_header_errors.get(_cache_key(self.path))

    def metadata(self, path: Optional[Path] = None) -> dict[str, Any]:
        """The file's metadata: safetensors' string map, or a GGUF's scalar fields.

        GGUF values keep their type -- strings, numbers, booleans -- because llama.cpp records hyperparameters
        as numbers. Array fields (the tokenizer vocabulary, for one) are left out: nothing identifies by them,
        and they are most of a header's size.
        """
        path = path or self.path
        key = _cache_key(path)
        if key in self._metadata_cache:
            return self._metadata_cache[key]
        if path.suffix == ".gguf":
            self._cache_gguf_header(path)
            return self._metadata_cache[key]

        try:
            with safe_open(path, framework="pt", device="cpu") as f:
                metadata = f.metadata()
                assert isinstance(metadata, dict)
        except Exception as e:
            metadata = {}
            self._metadata_errors[key] = f"{type(e).__name__}: {e}"

        self._metadata_cache[key] = metadata
        return metadata

    def comfy_quant_markers(self, path: Optional[Path] = None) -> dict[str, dict[str, Any]]:
        """Every ``<layer>.comfy_quant`` marker of a safetensors file, read from the file without its tensor data.

        A method so a stripped test model, which has no tensor bytes to read them from, can answer from what it
        recorded. Raises for a file that is not readable safetensors.
        """
        from invokeai.backend.quantization.int8_convrot import read_comfy_quant_markers

        return read_comfy_quant_markers(path or self.path)

    def metadata_read_error(self, path: Optional[Path] = None) -> Optional[str]:
        """Why `metadata()` could not read the file, or None if it could.

        `metadata()` returns `{}` for an unreadable file, which is indistinguishable from a readable one
        without metadata; this tells the two apart without a second parse.
        """
        path = path or self.path
        self.metadata(path)
        return self._metadata_errors.get(_cache_key(path))

    def repo_variant(self) -> Optional[ModelRepoVariant]:
        if self.path.is_file():
            return None

        weight_files = list(self.path.glob("**/*.safetensors"))
        weight_files.extend(list(self.path.glob("**/*.bin")))
        for x in weight_files:
            if ".fp16" in x.suffixes:
                return ModelRepoVariant.FP16
            if "openvino_model" in x.name:
                return ModelRepoVariant.OpenVINO
            if "flax_model" in x.name:
                return ModelRepoVariant.Flax
            if x.suffix == ".onnx":
                return ModelRepoVariant.ONNX
        return ModelRepoVariant.Default

    def header_state_dict(self, path: Optional[Path] = None) -> StateDict:
        """A safetensors or GGUF file's tensor names, shapes and dtypes, from its header alone.

        Unlike `load_state_dict`, a safetensors header that cannot be read, or that names a dtype this build does not
        know, is an error here, never a reason to read the whole file.

        Raises:
            ValueError: The header could not be parsed. OSError: The file could not be read.
        """
        path = self.resolve_weight_file(path)
        if path.suffix.lower() == ".gguf":
            try:
                return self.load_state_dict(path)
            except ValueError:
                if (error := self._gguf_os_errors.get(_cache_key(path))) is not None:
                    raise copy.copy(error) from None
                raise
        return safetensors_meta_state_dict(path)

    def header_metadata(self, path: Optional[Path] = None) -> dict[str, Any]:
        """A safetensors or GGUF file's metadata. Unlike `metadata`, a safetensors file is read on every call, and one
        that cannot be read is an error here rather than an empty dict.

        Raises:
            ValueError: The file is not complete safetensors. OSError: The file could not be read.
        """
        path = self.resolve_weight_file(path)
        if path.suffix.lower() == ".gguf":
            return self.metadata(path)
        try:
            with safe_open(path, framework="pt", device="cpu") as f:
                return f.metadata() or {}
        except SafetensorError as e:
            raise ValueError(f"{path.name} is not a complete safetensors file ({e})") from None

    def load_state_dict(self, path: Optional[Path] = None) -> StateDict:
        path = self.resolve_weight_file(path)
        key = _cache_key(path)
        if key in self._state_dict_cache:
            return self._state_dict_cache[key]

        if path.suffix == ".gguf":
            if key not in self._metadata_cache:
                self._cache_gguf_header(path)
            if key in self._state_dict_cache:
                return self._state_dict_cache[key]
            if key in self._gguf_state_errors:
                raise ValueError(self._gguf_state_errors[key])
            raise ValueError(self._metadata_errors[key])

        with SilenceWarnings():
            if path.suffix.endswith((".ckpt", ".pt", ".pth", ".bin")):
                scan_result = scan_file_path(path)
                if scan_result.infected_files != 0:
                    if get_config().unsafe_disable_picklescan:
                        logger.warning(
                            f"The model {path.stem} is potentially infected by malware, but picklescan is disabled. "
                            "Proceeding with caution."
                        )
                    else:
                        raise RuntimeError(
                            f"The model {path.stem} is potentially infected by malware. Aborting import."
                        )
                if scan_result.scan_err:
                    if get_config().unsafe_disable_picklescan:
                        logger.warning(
                            f"Error scanning the model at {path.stem} for malware, but picklescan is disabled. "
                            "Proceeding with caution."
                        )
                    else:
                        raise RuntimeError(f"Error scanning the model at {path.stem} for malware. Aborting import.")
                # `meta` for the same reason the safetensors branch reads only the header: identification
                # needs the shapes, not the weights, and torch skips reading the storages entirely.
                checkpoint = torch.load(path, map_location="meta")
                assert isinstance(checkpoint, dict)
            elif path.suffix.endswith(".safetensors"):
                if _is_sdnq_safetensors(path):
                    checkpoint = sdnq_sd_loader(path, compute_dtype=torch.float32)
                else:
                    try:
                        checkpoint = safetensors_meta_state_dict(path)
                    except Exception:
                        logger.debug(f"Could not read the safetensors header of {path}, loading the whole file")
                        checkpoint = safetensors.torch.load_file(path)
            else:
                raise ValueError(f"Unrecognized model extension: {path.suffix}")

        state_dict = unwrap_state_dict(checkpoint)

        # Normalize PEFT named-adapter keys (e.g. `lora_A.default.weight` → `lora_A.weight`).
        # Pattern is LoRA-specific, so this is a no-op for non-LoRA state dicts.
        state_dict = normalize_peft_adapter_names(state_dict)

        self._state_dict_cache[key] = state_dict
        return state_dict

    def resolve_weight_file(self, path: Optional[Path] = None) -> Path:
        if not path:
            weight_files = list(self.weight_files())
            match weight_files:
                case []:
                    raise ValueError("No weight files found for this model")
                case [p]:
                    return p
                case ps if len(ps) >= 2:
                    raise ValueError(
                        f"Multiple weight files found for this model: {ps}. "
                        f"Please specify the intended file using the 'path' argument"
                    )
        return path
