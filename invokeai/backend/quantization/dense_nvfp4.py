"""Header-first, incremental NVFP4 encoding for explicitly selected dense checkpoints."""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from invokeai.backend.quantization.fp8_scaled import INPUT_SCALE_SUFFIXES, WEIGHT_SCALE_SUFFIXES
from invokeai.backend.quantization.load_plan import reserve_for_load
from invokeai.backend.quantization.nvfp4 import NVFP4Payload, dequantize_nvfp4_weight, quantize_dense_to_nvfp4
from invokeai.backend.util.devices import device_is_integrated_cuda
from invokeai.backend.util.ram import HostMemoryReserver

_DENSE_DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}
_QUANTIZATION_SUFFIXES = (
    *WEIGHT_SCALE_SUFFIXES,
    *INPUT_SCALE_SUFFIXES,
    ".comfy_quant",
    ".pre_quant_scale",
    ".weight_scale_2",
)
_CUDA_STAGING_BYTES = 256 * 2**20
_CUDA_ROW_CHUNK = 1024
_CPU_ROW_CHUNK = 128
_SCRATCH_BYTES_PER_ELEMENT = 64
_CUDA_HEADROOM_SLACK = 512 * 2**20


@dataclass(frozen=True)
class _RawTensor:
    shape: tuple[int, ...]
    dtype: torch.dtype
    storage_bytes: int


@dataclass(frozen=True)
class _OutputView:
    key: str
    raw_key: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    storage_offset: int
    start: int
    end: int
    contiguous: bool


@dataclass(frozen=True)
class _Candidate:
    path: str
    output_key: str
    raw_key: str
    shape: tuple[int, int]
    source_bytes: int
    packed_bytes: int
    row_chunk: int
    encode_device: torch.device
    host_scratch_bytes: int


def read_dense_nvfp4(
    path: Path,
    model: torch.nn.Module,
    dtype: torch.dtype,
    *,
    device: torch.device,
    targets: frozenset[str],
    skip_patterns: Iterable[str],
    reserve: HostMemoryReserver,
    select: Callable[[dict[str, str]], Mapping[str, str]] | None,
    convert: Callable[[dict[str, Any]], dict[str, Any]] | None,
) -> tuple[dict[str, torch.Tensor], dict[str, NVFP4Payload]] | None:
    """Admit a proven dense source, then pread and convert one tensor at a time.

    ``select`` maps normalized keys to raw file keys. ``convert`` is run on meta tensors before
    reading so its output views can be recreated from each owned pread tensor. A converter that
    allocates, changes dtype or otherwise breaks that view mapping declines this path.
    """
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu", backend="pread") as file:
        raw_keys = list(file.keys())
        metadata = file.metadata() or {}
        if not raw_keys or _has_quantization_hints(raw_keys, metadata):
            return None

        raw_tensors: dict[str, _RawTensor] = {}
        for raw_key in raw_keys:
            header_slice = file.get_slice(raw_key)
            source_dtype = _DENSE_DTYPES.get(header_slice.get_dtype())
            if source_dtype is None:
                return None
            shape = tuple(header_slice.get_shape())
            raw_tensors[raw_key] = _RawTensor(
                shape=shape,
                dtype=source_dtype,
                storage_bytes=math.prod(shape) * source_dtype.itemsize,
            )

        raw_names = {key: key for key in raw_keys}
        selected = dict(select(raw_names)) if select is not None else raw_names
        if not selected or any(raw_key not in raw_tensors for raw_key in selected.values()):
            return None

        source_meta: dict[str, tuple[str, int]] = {}
        meta_by_raw: dict[str, torch.Tensor] = {}
        normalized_meta: dict[str, torch.Tensor] = {}
        for normalized_key, raw_key in selected.items():
            tensor = meta_by_raw.get(raw_key)
            if tensor is None:
                raw = raw_tensors[raw_key]
                tensor = torch.empty(raw.shape, dtype=raw.dtype, device="meta")
                meta_by_raw[raw_key] = tensor
            source_meta[normalized_key] = (raw_key, tensor.untyped_storage()._cdata)
            normalized_meta[normalized_key] = tensor

        converted_meta = convert(normalized_meta) if convert is not None else normalized_meta
        if not isinstance(converted_meta, dict):
            return None
        output_views = _map_output_views(converted_meta, source_meta, raw_tensors)
        if output_views is None:
            return None
        by_raw: dict[str, list[_OutputView]] = {}
        for output in output_views.values():
            by_raw.setdefault(output.raw_key, []).append(output)

        patterns = tuple(skip_patterns)
        candidates = _select_candidates(model, output_views, by_raw, targets, patterns, device)
        candidate_by_key = {candidate.output_key: candidate for candidate in candidates}
        candidate_keys = set(candidate_by_key)
        for raw_key, outputs in by_raw.items():
            packed_from_source = candidate_keys.intersection(output.key for output in outputs)
            if packed_from_source and len(packed_from_source) != len(outputs):
                return None
            if not _views_cover_storage(outputs, raw_tensors[raw_key].storage_bytes):
                return None
        all_packed_bytes = sum(candidate.packed_bytes for candidate in candidates)
        largest_source_bytes = max((raw_tensors[key].storage_bytes for key in by_raw), default=0)
        max_encoder_scratch = max((candidate.host_scratch_bytes for candidate in candidates), default=0)

        _admit(
            reserve,
            converted_meta,
            dtype,
            model,
            patterns,
            output_views,
            candidate_keys,
            all_packed_bytes,
            largest_source_bytes,
            max_encoder_scratch,
        )
        del normalized_meta, source_meta, meta_by_raw

        normalized_sd: dict[str, torch.Tensor] = {}
        payloads: dict[str, NVFP4Payload] = {}
        dense_fallbacks: set[str] = set()
        for raw_key, outputs in by_raw.items():
            raw_tensor = file.get_tensor(raw_key)
            raw_metadata = raw_tensors[raw_key]
            if tuple(raw_tensor.shape) != raw_metadata.shape or raw_tensor.dtype != raw_metadata.dtype:
                raise ValueError(f"{path.name}: tensor '{raw_key}' changed shape or dtype after its header was read.")
            if not raw_tensor.is_contiguous():
                raise ValueError(f"{path.name}: tensor '{raw_key}' was not contiguous after its header was read.")
            retained_views: dict[str, torch.Tensor] = {}
            try:
                for output in outputs:
                    value = raw_tensor.as_strided(output.shape, output.stride, output.storage_offset)
                    try:
                        candidate = candidate_by_key.get(output.key)
                        if candidate is None:
                            retained_views[output.key] = value
                            continue

                        payload = _encode_candidate(value, candidate)
                        if not _decoded_fits_dtype(payload, dtype):
                            del payload
                            if not _dense_cast_fits_dtype(value, dtype):
                                raise ValueError(
                                    f"nvfp4 layer '{candidate.path}': decoded weights do not fit {dtype}, and the "
                                    "dense alternative would also cast to non-finite values."
                                )
                            dense_fallbacks.add(output.key)
                            remaining = candidate_keys - dense_fallbacks
                            remaining_bytes = sum(
                                entry.packed_bytes for entry in candidates if entry.output_key in remaining
                            )
                            _admit(
                                reserve,
                                converted_meta,
                                dtype,
                                model,
                                patterns,
                                output_views,
                                remaining,
                                remaining_bytes,
                                largest_source_bytes,
                                max_encoder_scratch,
                            )
                            retained_views[output.key] = value.clone()
                            continue
                        payloads[candidate.path] = payload
                    finally:
                        del value
                normalized_sd.update(retained_views)
            finally:
                del retained_views, raw_tensor
        del converted_meta
        return normalized_sd, payloads


def _has_quantization_hints(raw_keys: list[str], metadata: Mapping[str, Any]) -> bool:
    if any(key.endswith((*_QUANTIZATION_SUFFIXES, "_quantization_metadata")) for key in raw_keys):
        return True
    if any("quant" in key.casefold() or "full_precision_matrix_mult" in key.casefold() for key in metadata):
        return True
    return any("full_precision_matrix_mult" in str(value).casefold() for value in metadata.values())


def _map_output_views(
    converted_meta: dict[str, Any],
    source_meta: Mapping[str, tuple[str, int]],
    raw_tensors: Mapping[str, _RawTensor],
) -> dict[str, _OutputView] | None:
    sources_by_storage = {storage_id: (raw_key, raw_tensors[raw_key]) for raw_key, storage_id in source_meta.values()}
    outputs: dict[str, _OutputView] = {}
    for key, tensor in converted_meta.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor) or not tensor.is_meta:
            return None
        source = sources_by_storage.get(tensor.untyped_storage()._cdata)
        if source is None:
            return None
        raw_key, raw = source
        if tensor.dtype != raw.dtype or tensor.layout is not torch.strided:
            return None
        start, end = _storage_bounds(tensor)
        if start < 0 or end > raw.storage_bytes:
            return None
        outputs[key] = _OutputView(
            key=key,
            raw_key=raw_key,
            shape=tuple(tensor.shape),
            dtype=tensor.dtype,
            stride=tuple(tensor.stride()),
            storage_offset=tensor.storage_offset(),
            start=start,
            end=end,
            contiguous=tensor.is_contiguous(),
        )
    return outputs


def _select_candidates(
    model: torch.nn.Module,
    output_views: Mapping[str, _OutputView],
    by_raw: Mapping[str, list[_OutputView]],
    targets: frozenset[str],
    patterns: tuple[str, ...],
    device: torch.device,
) -> list[_Candidate]:
    if not targets:
        return []

    modules = list(model.named_modules(remove_duplicate=False))
    module_names: dict[int, list[str]] = {}
    model_weight_ranges: list[tuple[str, int, int, int, int]] = []
    for path, module in modules:
        module_names.setdefault(id(module), []).append(path)
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.numel():
            start, end = _storage_bounds(weight)
            model_weight_ranges.append((path, id(weight), weight.untyped_storage()._cdata, start, end))

    cuda_free, unified = _cuda_memory_info(device)
    eligible: dict[str, tuple[str, str, torch.nn.Linear]] = {}
    for path, module in modules:
        weight_key = f"{path}.weight"
        view = output_views.get(weight_key)
        if (
            not path
            or not isinstance(module, torch.nn.Linear)
            or view is None
            or not (set(path.split(".")) & targets)
            or any(pattern in weight_key for pattern in patterns)
            or not view.contiguous
            or view.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            continue
        rows, cols = view.shape
        if rows <= 0 or cols <= 0 or rows % 128 or cols % 64 or tuple(module.weight.shape) != view.shape:
            continue
        bias_view = output_views.get(f"{path}.bias")
        if (bias_view is None) != (module.bias is None):
            continue
        if bias_view is not None and tuple(module.bias.shape) != bias_view.shape:
            continue
        if len(module_names[id(module)]) != 1:
            continue
        model_weight = module.weight
        model_storage = model_weight.untyped_storage()._cdata
        model_start, model_end = _storage_bounds(model_weight)
        if any(
            other_path != path
            and (other_param == id(model_weight) or other_storage == model_storage)
            and model_start < other_end
            and other_start < model_end
            for other_path, other_param, other_storage, other_start, other_end in model_weight_ranges
        ):
            continue
        eligible[path] = (weight_key, view.raw_key, module)

    del modules, model_weight_ranges
    overlapping_paths: set[str] = set()
    for path, (weight_key, raw_key, _module) in eligible.items():
        current = output_views[weight_key]
        for sibling in by_raw[raw_key]:
            if sibling.key == weight_key or current.start >= sibling.end or sibling.start >= current.end:
                continue
            overlapping_paths.add(path)
            sibling_path = sibling.key.removesuffix(".weight") if sibling.key.endswith(".weight") else None
            if sibling_path in eligible:
                overlapping_paths.add(sibling_path)

    plans: list[_Candidate] = []
    for path, (weight_key, raw_key, _module) in eligible.items():
        if path in overlapping_paths:
            continue
        view = output_views[weight_key]
        rows, cols = view.shape
        source_bytes = rows * cols * view.dtype.itemsize
        row_chunk, encode_device = _encoding_plan(device, source_bytes, view.shape, cuda_free)
        elements = rows * cols
        arrays = elements + elements // 8
        chunk_scratch = min(row_chunk, rows) * cols * _SCRATCH_BYTES_PER_ELEMENT
        host_scratch = arrays + chunk_scratch if encode_device.type == "cpu" or unified else 0
        if unified and encode_device.type == "cuda":
            host_scratch += source_bytes
        plans.append(
            _Candidate(
                path=path,
                output_key=weight_key,
                raw_key=raw_key,
                shape=(rows, cols),
                source_bytes=source_bytes,
                packed_bytes=elements // 2 + elements // 16 + torch.float32.itemsize,
                row_chunk=row_chunk,
                encode_device=encode_device,
                host_scratch_bytes=host_scratch,
            )
        )
    return plans


def _cuda_memory_info(device: torch.device) -> tuple[int | None, bool]:
    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        return None, False
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    return int(free_bytes), device_is_integrated_cuda(device)


def _encoding_plan(
    device: torch.device, source_bytes: int, shape: tuple[int, ...], cuda_free: int | None
) -> tuple[int, torch.device]:
    if device.type == "cuda" and source_bytes <= _CUDA_STAGING_BYTES and cuda_free is not None:
        elements = shape[0] * shape[1]
        chunk_scratch = min(_CUDA_ROW_CHUNK, shape[0]) * shape[1] * _SCRATCH_BYTES_PER_ELEMENT
        device_peak = source_bytes + elements + elements // 2 + elements // 8 + chunk_scratch
        slack = max(_CUDA_HEADROOM_SLACK, device_peak // 4)
        if cuda_free >= device_peak + slack:
            return _CUDA_ROW_CHUNK, device
    return _CPU_ROW_CHUNK, torch.device("cpu")


def _admit(
    reserve: HostMemoryReserver,
    state_dict: Mapping[str, torch.Tensor],
    dtype: torch.dtype,
    model: torch.nn.Module,
    patterns: tuple[str, ...],
    output_views: Mapping[str, _OutputView],
    packed_keys: set[str],
    packed_bytes: int,
    largest_source_bytes: int,
    max_encoder_scratch: int,
) -> None:
    retained = [view for key, view in output_views.items() if key not in packed_keys]
    retained_cast_bytes = sum(math.prod(view.shape) * dtype.itemsize for view in retained)
    retained_storage_bytes = sum(_union_bytes(group) for group in _views_by_raw(retained).values())
    final_output_bytes = packed_bytes + max(retained_cast_bytes, retained_storage_bytes)
    reserve_for_load(
        reserve,
        state_dict,
        dtype,
        keep_fp8=False,
        model=model,
        fp8_layers={},
        nvfp4_payloads={},
        skip_patterns=patterns,
        extra_host_bytes=final_output_bytes + largest_source_bytes + max_encoder_scratch,
        folded_keys=packed_keys,
        folded_output_bytes=packed_bytes,
    )


def _views_by_raw(views: Iterable[_OutputView]) -> dict[str, list[_OutputView]]:
    grouped: dict[str, list[_OutputView]] = {}
    for view in views:
        grouped.setdefault(view.raw_key, []).append(view)
    return grouped


def _union_bytes(views: list[_OutputView]) -> int:
    intervals = sorted((view.start, view.end) for view in views if view.end > view.start)
    if not intervals:
        return 0
    start, end = intervals[0]
    total = 0
    for next_start, next_end in intervals[1:]:
        if next_start > end:
            total += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return total + end - start


def _views_cover_storage(views: list[_OutputView], storage_bytes: int) -> bool:
    intervals = sorted((view.start, view.end) for view in views if view.end > view.start)
    if not intervals or intervals[0][0] != 0:
        return False
    end = 0
    for start, stop in intervals:
        if start > end:
            return False
        end = max(end, stop)
    return end == storage_bytes


def _storage_bounds(tensor: torch.Tensor) -> tuple[int, int]:
    start = tensor.storage_offset() * tensor.element_size()
    if not tensor.numel():
        return start, start
    last = tensor.storage_offset() + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return start, (last + 1) * tensor.element_size()


def _encode_candidate(weight: torch.Tensor, candidate: _Candidate) -> NVFP4Payload:
    source = weight if weight.device == candidate.encode_device else weight.to(candidate.encode_device)
    try:
        payload = quantize_dense_to_nvfp4(source, candidate.path, row_chunk=candidate.row_chunk)
        return NVFP4Payload(
            weight=payload.weight.to(device="cpu"),
            weight_scale=payload.weight_scale.to(device="cpu"),
            weight_scale_2=payload.weight_scale_2.to(device="cpu"),
        )
    finally:
        if source is not weight:
            del source


def _decoded_fits_dtype(payload: NVFP4Payload, dtype: torch.dtype) -> bool:
    try:
        maximum = torch.finfo(dtype).max
    except TypeError:
        maximum = 0.0
    # The greatest E4M3FN scale is 448 and the greatest E2M1 code is 6, bounding decode by g * 2688.
    bound = payload.weight_scale_2.float().reshape(()).mul(2688.0)
    if bool(torch.isfinite(bound).item()) and float(bound) < maximum * 0.9:
        return True
    for start in range(0, payload.out_features, 128):
        stop = min(start + 128, payload.out_features)
        decoded = dequantize_nvfp4_weight(
            payload.weight[start:stop],
            payload.weight_scale[start:stop],
            payload.weight_scale_2,
            dtype,
        )
        finite = bool(torch.isfinite(decoded).all().item())
        del decoded
        if not finite:
            return False
    return True


def _dense_cast_fits_dtype(weight: torch.Tensor, dtype: torch.dtype) -> bool:
    for start in range(0, weight.shape[0], _CPU_ROW_CHUNK):
        cast = weight[start : start + _CPU_ROW_CHUNK].to(dtype)
        finite = bool(torch.isfinite(cast).all().item())
        del cast
        if not finite:
            return False
    return True
