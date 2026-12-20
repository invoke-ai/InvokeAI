"""Write a dense single-file checkpoint in one of InvokeAI's supported storage formats."""

import errno
import json
import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import torch

from invokeai.backend.quantization.dense_weights import _NVFP4_MARKER_BYTES, plan_dense_weights, read_dense_weights
from invokeai.backend.quantization.fp8_scaled import INVOKEAI_GENERATED_FP8_HINT, QUANT_METADATA_KEY
from invokeai.backend.quantization.nvfp4 import NVFP4Payload
from invokeai.backend.util.ram import HostMemoryReserver

Storage = Literal["fp8_scaled", "int8", "nvfp4"]


def write_quantized_checkpoint(
    source_path: Path,
    staging_path: Path,
    model: torch.nn.Module,
    dtype: torch.dtype,
    *,
    storage: Storage,
    device: torch.device,
    targets: frozenset[str],
    skip_patterns: tuple[str, ...],
    reserve: HostMemoryReserver,
    select: Callable[[dict[str, str]], Mapping[str, str]] | None,
    convert: Callable[[dict[str, Any]], dict[str, Any]] | None,
    output_key_map: Mapping[str, str] | None = None,
    check_cancelled: Callable[[], None],
    report_progress: Callable[[float], None],
) -> None:
    """Encode and exclusively write a self-contained safetensors checkpoint.

    The source and output contain model-space tensors. Family loaders supply their normal selector and key converter,
    which are also used by dense loading. Progress is a monotonic fraction from 0 to 1. Cancellation is checked during
    metadata planning, tensor reads, and each encoder row chunk. The safetensors serializer itself is synchronous.
    """
    if staging_path.suffix != ".safetensors":
        raise ValueError("A quantized copy must be staged as a .safetensors file.")
    check_cancelled()
    report_progress(0.0)
    plan = plan_dense_weights(
        source_path,
        model,
        dtype,
        storage=storage,
        device=device,
        targets=targets,
        skip_patterns=skip_patterns,
        select=select,
        convert=convert,
        check_cancelled=check_cancelled,
    )
    if not plan.available:
        raise ValueError(plan.reason or "No eligible dense weights were found for this storage format.")
    if not staging_path.parent.is_dir():
        raise FileNotFoundError(f"The staging directory does not exist: {staging_path.parent}")
    if shutil.disk_usage(staging_path.parent).free < plan.estimated_output_bytes:
        raise OSError(
            errno.ENOSPC,
            f"Insufficient free disk space to write the quantized copy. Need about "
            f"{plan.estimated_output_bytes / 2**30:.2f} GiB.",
            str(staging_path),
        )
    check_cancelled()

    fd = os.open(staging_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        dense = read_dense_weights(
            source_path,
            model,
            dtype,
            storage=storage,
            device=device,
            targets=targets,
            skip_patterns=skip_patterns,
            reserve=reserve,
            select=select,
            convert=convert,
            check_cancelled=check_cancelled,
            report_progress=lambda value: report_progress(0.05 + 0.8 * value / 0.85),
        )
        if dense is None:
            raise ValueError("The dense checkpoint became unsupported before encoding completed.")

        state_dict = dense.state_dict
        metadata = {key: value for key, value in plan.metadata.items() if key != QUANT_METADATA_KEY}
        if storage == "fp8_scaled":
            if not dense.generated_fp8:
                raise ValueError("No FP8 weights could be encoded safely for this checkpoint.")
            metadata[QUANT_METADATA_KEY] = json.dumps(
                {
                    "layers": {
                        _map_output_layer_path(path, output_key_map): {
                            "format": "float8_e4m3fn",
                            INVOKEAI_GENERATED_FP8_HINT: True,
                        }
                        for path in sorted(dense.generated_fp8)
                    }
                },
                separators=(",", ":"),
            )
        elif storage == "int8":
            encoded_count = sum(key.endswith(".comfy_quant") for key in state_dict)
            if not encoded_count:
                raise ValueError("No INT8 weights could be encoded safely for this checkpoint.")
        else:
            if not dense.nvfp4_payloads:
                raise ValueError("No NVFP4 weights could be encoded safely for this checkpoint.")
            _attach_nvfp4_payloads(state_dict, dense.nvfp4_payloads)

        if output_key_map is not None:
            state_dict = _map_output_keys(state_dict, output_key_map)

        check_cancelled()
        report_progress(0.9)
        from safetensors.torch import save_file

        save_file(state_dict, staging_path, metadata=metadata or None)
        check_cancelled()
        report_progress(1.0)
    except BaseException:
        staging_path.unlink(missing_ok=True)
        raise


def _map_output_layer_path(path: str, output_key_map: Mapping[str, str] | None) -> str:
    if output_key_map is None:
        return path
    raw_weight = output_key_map.get(f"{path}.weight")
    if raw_weight is None or not raw_weight.endswith(".weight"):
        raise ValueError(f"Cannot map generated quantized layer '{path}' to its output checkpoint key.")
    return raw_weight.removesuffix(".weight")


def _map_output_keys(
    state_dict: Mapping[str, torch.Tensor], output_key_map: Mapping[str, str]
) -> dict[str, torch.Tensor]:
    suffixes = (".weight_scale", ".weight_scale_2", ".comfy_quant")
    mapped: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        output_key = output_key_map.get(key)
        if output_key is None:
            for suffix in suffixes:
                if key.endswith(suffix):
                    raw_weight = output_key_map.get(f"{key[: -len(suffix)]}.weight")
                    if raw_weight is not None and raw_weight.endswith(".weight"):
                        output_key = f"{raw_weight.removesuffix('.weight')}{suffix}"
                    break
        if output_key is None:
            raise ValueError(f"Cannot map quantized checkpoint key '{key}' to its output key.")
        if output_key in mapped:
            raise ValueError(f"Quantized checkpoint key mapping collides at '{output_key}'.")
        mapped[output_key] = tensor
    return mapped


def _attach_nvfp4_payloads(state_dict: dict[str, torch.Tensor], payloads: Mapping[str, NVFP4Payload]) -> None:
    for path, payload in payloads.items():
        for key, tensor in (
            (f"{path}.weight", payload.weight),
            (f"{path}.weight_scale", payload.weight_scale),
            (f"{path}.weight_scale_2", payload.weight_scale_2),
            (f"{path}.comfy_quant", torch.tensor(list(_NVFP4_MARKER_BYTES), dtype=torch.uint8)),
        ):
            if key in state_dict:
                raise ValueError(f"Cannot export NVFP4 layer '{path}': generated key {key!r} already exists.")
            state_dict[key] = tensor
