"""Header validation for native SD3 safetensors transformer checkpoints."""

import math
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from safetensors import SafetensorError, safe_open

from invokeai.backend.model_manager.checkpoint_prefix import CheckpointPrefix
from invokeai.backend.model_manager.model_on_disk import read_safetensors_header, read_safetensors_index
from invokeai.backend.quantization.fp8_scaled import parse_quantization_metadata
from invokeai.backend.sd3.checkpoint_layout import is_sd3_mmdit, sd3_transformer_config, validate_mmdit_shapes

if TYPE_CHECKING:
    from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel

_COMPONENT_PREFIXES = ("first_stage_model.", "text_encoders.")
_DENSE_DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}
# Match MAX_HEADER_SIZE in the safetensors format reader.
_MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
_GEOMETRY_RANKS = {
    "x_embedder.proj.weight": (4,),
    "context_embedder.weight": (2,),
    "y_embedder.mlp.0.weight": (2,),
    "final_layer.linear.weight": (2,),
    "joint_blocks.0.x_block.attn.ln_q.weight": (1,),
    "pos_embed": (2, 3),
}


@dataclass(frozen=True)
class TensorInfo:
    shape: tuple[int, ...]
    dtype: str

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * _DENSE_DTYPES[self.dtype].itemsize


@dataclass(frozen=True)
class SD3CheckpointHeader:
    prefix: str
    tensors: dict[str, TensorInfo]


def _match_header(tensors: dict[str, TensorInfo]) -> SD3CheckpointHeader | None:
    prefix = CheckpointPrefix.detect(tensors)
    transformer = prefix.strip(tensors, drop_foreign=True)
    if not is_sd3_mmdit(transformer, allow_missing_first_qkv=True):
        return None
    if prefix.prefix and len(transformer) != len(tensors):
        extra = next(key for key in tensors if not key.startswith(prefix.prefix))
        raise ValueError(f"unexpected tensor '{extra}' outside the SD3 transformer prefix '{prefix.prefix}'")
    return SD3CheckpointHeader(prefix.prefix, transformer)


def _index_tensors(entries: dict[str, Any]) -> dict[str, TensorInfo]:
    tensors = {}
    for key in sorted(entries):  # Match safe_open.keys() order for validation errors.
        if not key.startswith(_COMPONENT_PREFIXES):
            entry = entries[key]
            dtype, shape = (entry["dtype"], entry["shape"]) if isinstance(entry, dict) else entry[:2]
            tensors[key] = TensorInfo(tuple(shape), dtype)
    return tensors


def _raise_if_corrupt_sd3(path: Path, error: SafetensorError) -> None:
    # A corrupt payload can still have a complete header that identifies it as SD3.
    try:
        raw_header = read_safetensors_header(path, max_header_bytes=_MAX_SAFETENSORS_HEADER_BYTES)
    except ValueError:
        return
    if _match_header(_index_tensors(raw_header)):
        raise ValueError(f"invalid safetensors file: {error}") from error


def _validate_header(tensors: dict[str, TensorInfo], metadata: dict[str, str] | None) -> SD3CheckpointHeader | None:
    header = _match_header(tensors)
    if header is None:
        return None
    for name, info in header.tensors.items():
        if info.dtype not in _DENSE_DTYPES:
            raise ValueError(f"'{name}' has dtype {info.dtype}; SD3 checkpoints require FP16, BF16 or FP32")
        if any(dim <= 0 for dim in info.shape):
            raise ValueError(f"'{name}' has an empty dimension in shape {info.shape}")
    # Ignore metadata declarations belonging to components this reader never loads.
    for layer, hint in parse_quantization_metadata(metadata).items():
        bare_layer = layer.removeprefix(header.prefix)
        if f"{bare_layer}.weight" in header.tensors and (not isinstance(hint, Mapping) or "format" in hint):
            raise ValueError(f"'{layer}' declares quantization; SD3 checkpoints require dense transformer weights")
    return header


def read_sd3_checkpoint_header(path: Path) -> SD3CheckpointHeader | None:
    """Identify and size a native SD3 checkpoint without mapping the file before admission."""
    if path.suffix.lower() != ".safetensors":
        return None
    try:
        entries, metadata = read_safetensors_index(path)
    except SafetensorError as e:
        _raise_if_corrupt_sd3(path, e)
        return None
    return _validate_header(_index_tensors(entries), metadata)


@contextmanager
def open_sd3_checkpoint(
    path: Path, *, backend: Literal["mmap", "pread"] = "pread"
) -> Iterator[tuple[SD3CheckpointHeader, safe_open] | None]:
    """Validate the same open file that will serve the tensor reads."""
    if path.suffix.lower() != ".safetensors":
        yield None
        return

    with ExitStack() as stack:
        try:
            file = stack.enter_context(safe_open(path, framework="pt", device="cpu", backend=backend))
        except SafetensorError as e:
            _raise_if_corrupt_sd3(path, e)
            yield None
            return

        tensors = {}
        for key in file.keys():
            if not key.startswith(_COMPONENT_PREFIXES):
                tensor = file.get_slice(key)
                tensors[key] = TensorInfo(tuple(tensor.get_shape()), tensor.get_dtype())
        header = _validate_header(tensors, file.metadata())
        yield (header, file) if header is not None else None


def build_sd3_checkpoint_transformer(tensors: Mapping[str, TensorInfo]) -> "SD3Transformer2DModel":
    """Build a storage-free transformer and check every native tensor against its destination."""
    from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel

    for name, ranks in _GEOMETRY_RANKS.items():
        info = tensors.get(name)
        if info is not None and len(info.shape) not in ranks:
            expected = " or ".join(map(str, ranks))
            raise ValueError(f"'{name}' must have rank {expected}, got shape {info.shape}")

    config = sd3_transformer_config(tensors)
    if (config["in_channels"], config["out_channels"], config["patch_size"]) != (16, 16, 2):
        raise ValueError("SD3 requires 16 input/output latent channels and a patch size of 2")
    if config["caption_projection_dim"] != config["num_attention_heads"] * config["attention_head_dim"]:
        raise ValueError("the context projection width must match the transformer width")
    # The device context is thread-local. The learned position buffer and weights need no storage
    # while validating geometry.
    with torch.device("meta"):
        model = SD3Transformer2DModel(**config)
    validate_mmdit_shapes(tensors, config, model.state_dict())
    return model
