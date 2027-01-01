"""Header-first, bounded dense-weight conversion for supported storage formats."""

import math
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from logging import DEBUG, Logger
from pathlib import Path
from typing import Any, Literal, get_args

import torch

from invokeai.backend.model_manager.memory_capacity import (
    conversion_driver_free,
    discrete_cuda_conversion_free,
    qualified_cuda_conversion_free,
)
from invokeai.backend.quantization.fp8_scaled import (
    FP8_DTYPE,
    INPUT_SCALE_SUFFIXES,
    QUANT_METADATA_KEY,
    TRANSFORMER_KEY_PREFIXES,
    WEIGHT_SCALE_SUFFIXES,
    parse_quantization_metadata,
)
from invokeai.backend.quantization.int8_convrot import (
    CONVROT_GROUP_SIZE,
    Int8ConvrotPayload,
    Int8Rotation,
    _hadamard_build_peak_bytes,
    _scale_weight_in_place,
    dequantize_convrot_weight,
    detect_int8_rotation,
    int8_cpu_matmul_settings,
    quantize_dense_to_int8convrot,
    shared_regular_hadamard,
)
from invokeai.backend.quantization.load_plan import reserve_for_load
from invokeai.backend.quantization.nvfp4 import NVFP4Payload, dequantize_nvfp4_weight, quantize_dense_to_nvfp4
from invokeai.backend.quantization.torch_builds import (
    LINUX_GB10_DEVICE_PROFILE,
    WINDOWS_N1X_DEVICE_PROFILE,
    is_discrete_cuda_build,
    is_linux_gb10_build,
    is_windows_n1x_build,
)
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.oom import is_oom_error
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
_INT8_ROW_CHUNK = 256
_INT8_CUDA_ROW_CHUNK_ELEMENTS = 4_194_304
_INT8_CUDA_WIDTHS = frozenset({2048, 4096, 8192, 16384})
_INT8_DISCRETE_ROW_CHUNKS = {
    (2560, 2560): 1280,
    (6912, 2560): 1152,
    (3840, 3840): 640,
    (10240, 3840): 640,
    (2560, 6912): 512,
    (6144, 6144): 512,
    (1536, 6144): 512,
    (16384, 6144): 512,
    (3840, 10240): 256,
}
_FP8_DISCRETE_MIN_SOURCE_BYTES = 2 * 2**20
_SCRATCH_BYTES_PER_ELEMENT = 64
_CUDA_HEADROOM_SLACK = 512 * 2**20
_INT8_MARKER_BYTES = b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'
# The one list of formats dense weights convert to, which "Save quantized copy" can write and the routes accept.
DenseStorage = Literal["fp8_invokeai", "int8", "nvfp4"]
DENSE_STORAGES: tuple[DenseStorage, ...] = get_args(DenseStorage)
_NVFP4_MARKER_BYTES = b'{"format":"nvfp4"}'
_FULL_PRECISION_MATMUL_HINT = "full_precision_matrix_mult"


@dataclass(frozen=True)
class DenseWeights:
    state_dict: dict[str, torch.Tensor]
    nvfp4_payloads: dict[str, NVFP4Payload]
    generated_fp8: frozenset[str]


class DenseWeightsUnavailable(ValueError):
    """The record's source file is not a dense checkpoint its loader can convert; the message says why."""


@dataclass(frozen=True)
class DenseWeightsRecipe:
    """How one family's loader turns its dense single-file transformer into model-space weights.

    The loader returns it from `ModelLoader.dense_weights_recipe`. Convert-on-load and "Save quantized copy" take the
    same builder, selector, converter, targets and skip patterns from it, so a copy holds what the loader would build.
    """

    build_model: Callable[[], torch.nn.Module]
    """The meta-device model whose Linear layers the conversion validates source weights against."""
    targets: frozenset[str]
    select: Callable[[dict[str, str]], Mapping[str, str]]
    convert: Callable[[], Callable[[dict[str, Any]], dict[str, Any]] | None]
    """Makes the key converter for one read; converters keep state, so a read never shares one."""
    output_config_type: type
    """The config class a written copy must be identified as."""
    extra_skip_patterns: tuple[str, ...] = ()
    """Module-name patterns kept dense beyond the ones the built model declares."""
    output_keys_are_source: bool = False
    """The written file uses the source's key names instead of model-space names."""
    output_key_map: Mapping[str, str] | None = None
    """Model-space key to source key, for a copy written with `output_keys_are_source`."""
    choose_compute_dtype: Callable[[torch.device], torch.dtype] | None = None
    """The loader's decode dtype policy when it differs from the bfloat16-safe default."""


@dataclass
class DenseWeightsPlan:
    """Metadata-only dense storage plan shared by option discovery, loading, and export."""

    storage: DenseStorage
    encoded_layers: tuple[str, ...]
    reason: str | None
    estimated_output_bytes: int
    metadata: dict[str, str] = field(default_factory=dict)
    _raw_keys: list[str] = field(default_factory=list, repr=False)
    _selected: dict[str, str] = field(default_factory=dict, repr=False)
    _raw_tensors: dict[str, "_RawTensor"] = field(default_factory=dict, repr=False)
    _converted_meta: dict[str, Any] = field(default_factory=dict, repr=False)
    _output_views: dict[str, "_OutputView"] = field(default_factory=dict, repr=False)
    _by_raw: dict[str, list["_OutputView"]] = field(default_factory=dict, repr=False)
    _candidates: list["_Candidate"] = field(default_factory=list, repr=False)
    _skipped: dict[str, int] = field(default_factory=dict, repr=False)
    _largest_source_bytes: int = field(default=0, repr=False)
    _max_encoder_scratch: int = field(default=0, repr=False)
    _declined: bool = field(default=False, repr=False)

    @property
    def available(self) -> bool:
        return self.reason is None and bool(self.encoded_layers)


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
    cuda_peak_bytes: int
    int8_rotation: Int8Rotation | None


def _empty_plan(storage: DenseStorage, reason: str) -> DenseWeightsPlan:
    return DenseWeightsPlan(storage=storage, encoded_layers=(), reason=reason, estimated_output_bytes=0, _declined=True)


def _plan_dense_weights(
    file: Any,
    path: Path,
    model: torch.nn.Module,
    dtype: torch.dtype,
    *,
    storage: DenseStorage,
    device: torch.device,
    targets: frozenset[str],
    skip_patterns: Iterable[str],
    select: Callable[[dict[str, str]], Mapping[str, str]] | None,
    convert: Callable[[dict[str, Any]], dict[str, Any]] | None,
    estimate_output_bytes: bool,
    check_cancelled: Callable[[], None] | None = None,
) -> DenseWeightsPlan:
    raw_keys = list(file.keys())
    metadata = dict(file.metadata() or {})
    if not raw_keys:
        return _empty_plan(storage, "the source has no tensors")

    raw_names = {key: key for key in raw_keys}
    selected = dict(select(raw_names)) if select is not None else raw_names
    if not selected or any(raw_key not in raw_names for raw_key in selected.values()):
        return _empty_plan(storage, "the source selection is empty or names a missing tensor")
    selected_raw_keys = set(selected.values())

    raw_tensors: dict[str, _RawTensor] = {}
    for raw_key in selected_raw_keys:
        check_cancelled and check_cancelled()
        header_slice = file.get_slice(raw_key)
        source_dtype = _DENSE_DTYPES.get(header_slice.get_dtype())
        if source_dtype is None:
            return _empty_plan(storage, f"source tensor '{raw_key}' has an unsupported dtype")
        shape = tuple(header_slice.get_shape())
        raw_tensors[raw_key] = _RawTensor(
            shape=shape,
            dtype=source_dtype,
            storage_bytes=math.prod(shape) * source_dtype.itemsize,
        )

    source_meta: dict[str, tuple[str, int]] = {}
    meta_by_raw: dict[str, torch.Tensor] = {}
    normalized_meta: dict[str, torch.Tensor] = {}
    for normalized_key, raw_key in selected.items():
        check_cancelled and check_cancelled()
        tensor = meta_by_raw.get(raw_key)
        if tensor is None:
            raw = raw_tensors[raw_key]
            tensor = torch.empty(raw.shape, dtype=raw.dtype, device="meta")
            meta_by_raw[raw_key] = tensor
        source_meta[normalized_key] = (raw_key, tensor.untyped_storage()._cdata)
        normalized_meta[normalized_key] = tensor

    converted_meta = convert(normalized_meta) if convert is not None else normalized_meta
    if not isinstance(converted_meta, dict):
        return _empty_plan(storage, "the key conversion did not produce a state dict")
    output_views = _map_output_views(converted_meta, source_meta, raw_tensors, check_cancelled)
    if output_views is None:
        return _empty_plan(storage, "the key conversion did not preserve source tensor views")
    if _has_quantization_hints(raw_keys, metadata, selected, output_views, check_cancelled):
        return _empty_plan(storage, "the selected source already has quantized weights or quantization hints")
    by_raw: dict[str, list[_OutputView]] = {}
    for output in output_views.values():
        check_cancelled and check_cancelled()
        by_raw.setdefault(output.raw_key, []).append(output)

    patterns = tuple(skip_patterns)
    ambiguous_views = any(_views_overlap(outputs) for outputs in by_raw.values())
    candidates, skipped = _select_candidates(
        model, output_views, by_raw, targets, patterns, device, storage, dtype, check_cancelled
    )
    candidate_by_key = {candidate.output_key: candidate for candidate in candidates}
    candidate_keys = set(candidate_by_key)
    for raw_key, outputs in by_raw.items():
        packed_from_source = candidate_keys.intersection(output.key for output in outputs)
        if packed_from_source and len(packed_from_source) != len(outputs):
            return _empty_plan(storage, "a shared source tensor mixes converted and retained views")
        if not _views_cover_storage(outputs, raw_tensors[raw_key].storage_bytes):
            return _empty_plan(storage, "converted views do not cover their source storage")

    largest_source_bytes = max((raw_tensors[key].storage_bytes for key in by_raw), default=0)
    max_encoder_scratch = max((candidate.host_scratch_bytes for candidate in candidates), default=0)
    eligible_layers = tuple(sorted(candidate.path for candidate in candidates))
    reason = None
    if ambiguous_views:
        reason = "the key conversion produced overlapping source views"
    elif not eligible_layers:
        details = ", ".join(f"{name}={count}" for name, count in sorted(skipped.items()))
        reason = "no eligible dense Linear weights were found"
        if details:
            reason += f" ({details})"

    estimated_output_bytes = 0
    if estimate_output_bytes:
        output_tensor_bytes = 0
        for view in output_views.values():
            check_cancelled and check_cancelled()
            output_tensor_bytes += math.prod(view.shape) * view.dtype.itemsize
        for candidate in candidates:
            check_cancelled and check_cancelled()
            dense_bytes = math.prod(candidate.shape) * output_views[candidate.output_key].dtype.itemsize
            encoded_bytes = candidate.packed_bytes + (len(_NVFP4_MARKER_BYTES) if storage == "nvfp4" else 0)
            output_tensor_bytes += encoded_bytes - dense_bytes
        header_bytes = 1024
        for key, view in output_views.items():
            check_cancelled and check_cancelled()
            header_bytes += len(key.encode()) + 192 + 20 * len(view.shape)
        for key, value in metadata.items():
            check_cancelled and check_cancelled()
            header_bytes += len(key.encode()) + len(str(value).encode()) + 16
        if storage == "fp8_invokeai":
            header_bytes += sum(len(f"{path}.weight_scale".encode()) + 192 for path in eligible_layers)
            header_bytes += sum(len(path.encode()) + 128 for path in eligible_layers)
        elif storage == "int8":
            header_bytes += sum(
                len(f"{path}.{suffix}".encode()) + 192
                for path in eligible_layers
                for suffix in ("weight_scale", "comfy_quant")
            )
        elif storage == "nvfp4":
            header_bytes += sum(
                len(f"{path}.{suffix}".encode()) + 192
                for path in eligible_layers
                for suffix in ("weight_scale", "weight_scale_2", "comfy_quant")
            )
        estimated_output_bytes = output_tensor_bytes + header_bytes

    return DenseWeightsPlan(
        storage=storage,
        encoded_layers=eligible_layers,
        reason=reason,
        estimated_output_bytes=estimated_output_bytes,
        metadata=metadata,
        _raw_keys=raw_keys,
        _selected=selected,
        _raw_tensors=raw_tensors,
        _converted_meta=converted_meta,
        _output_views=output_views,
        _by_raw=by_raw,
        _candidates=candidates,
        _skipped=skipped,
        _largest_source_bytes=largest_source_bytes,
        _max_encoder_scratch=max_encoder_scratch,
    )


def plan_dense_weights(
    path: Path,
    model: torch.nn.Module,
    dtype: torch.dtype,
    *,
    storage: DenseStorage,
    device: torch.device,
    targets: frozenset[str],
    skip_patterns: Iterable[str],
    select: Callable[[dict[str, str]], Mapping[str, str]] | None,
    convert: Callable[[dict[str, Any]], dict[str, Any]] | None,
    check_cancelled: Callable[[], None] | None = None,
) -> DenseWeightsPlan:
    """Plan dense storage from safetensors metadata without reading tensor payloads."""
    if storage not in DENSE_STORAGES:
        raise ValueError(f"Unsupported dense weight storage format: {storage}")
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu", backend="pread") as file:
        return _plan_dense_weights(
            file,
            path,
            model,
            dtype,
            storage=storage,
            device=device,
            targets=targets,
            skip_patterns=skip_patterns,
            select=select,
            convert=convert,
            estimate_output_bytes=True,
            check_cancelled=check_cancelled,
        )


def read_dense_weights(
    path: Path,
    model: torch.nn.Module,
    dtype: torch.dtype,
    *,
    storage: DenseStorage,
    device: torch.device,
    targets: frozenset[str],
    skip_patterns: Iterable[str],
    reserve: HostMemoryReserver,
    select: Callable[[dict[str, str]], Mapping[str, str]] | None,
    convert: Callable[[dict[str, Any]], dict[str, Any]] | None,
    check_cancelled: Callable[[], None] | None = None,
    report_progress: Callable[[float], None] | None = None,
) -> DenseWeights | None:
    """Admit a proven dense source, then pread and convert one tensor at a time."""
    if storage not in DENSE_STORAGES:
        raise ValueError(f"Unsupported dense weight storage format: {storage}")
    from safetensors import safe_open

    logger = InvokeAILogger.get_logger(__name__)
    with safe_open(path, framework="pt", device="cpu", backend="pread") as file:
        patterns = tuple(skip_patterns)
        plan = _plan_dense_weights(
            file,
            path,
            model,
            dtype,
            storage=storage,
            device=device,
            targets=targets,
            skip_patterns=patterns,
            select=select,
            convert=convert,
            estimate_output_bytes=False,
            check_cancelled=check_cancelled,
        )
        if plan._declined:
            logger.info("Dense storage request '%s' skipped for %s: %s.", storage, path.name, plan.reason)
            return None
        check_cancelled and check_cancelled()
        candidate_keys = {candidate.output_key for candidate in plan._candidates}
        packed_bytes = sum(candidate.packed_bytes for candidate in plan._candidates)

        def admit_plan(dense_fallbacks: set[str] | None = None) -> int:
            if dense_fallbacks:
                remaining = candidate_keys - dense_fallbacks
                remaining_bytes = sum(
                    candidate.packed_bytes for candidate in plan._candidates if candidate.output_key in remaining
                )
            else:
                remaining = candidate_keys
                remaining_bytes = packed_bytes
            return _admit(
                reserve,
                plan._converted_meta,
                dtype,
                model,
                patterns,
                plan._output_views,
                remaining,
                remaining_bytes,
                plan._largest_source_bytes,
                plan._max_encoder_scratch,
            )

        try:
            host_peak = admit_plan()
        except MemoryError:
            if not any(candidate.encode_device.type == "cuda" for candidate in plan._candidates):
                raise
            initial_scratch_bytes = plan._max_encoder_scratch
            # Re-plan the whole read on CPU before touching a source tensor. The reservation callback is the
            # host-memory authority, and the CPU estimate must be smaller before a second admission is useful.
            _replan_on_cpu(plan)
            if plan._max_encoder_scratch >= initial_scratch_bytes:
                raise
            logger.info(
                "CUDA %s staging did not pass host admission for %s; retrying the full read on CPU.",
                storage,
                path.name,
            )
            host_peak = admit_plan()
        if storage in ("fp8_invokeai", "int8") and logger.isEnabledFor(DEBUG):
            cuda_peaks = [candidate.cuda_peak_bytes for candidate in plan._candidates if candidate.cuda_peak_bytes]
            cuda_peak = max(cuda_peaks, default=0)
            logger.debug(
                "Dense storage plan '%s' for %s on %s: cpu_layers=%d cuda_layers=%d "
                "host_peak_bytes=%d cuda_peak_bytes=%d cuda_headroom_bytes=%d.",
                storage,
                path.name,
                device,
                len(plan._candidates) - len(cuda_peaks),
                len(cuda_peaks),
                host_peak,
                cuda_peak,
                _cuda_headroom(cuda_peak) if cuda_peak else 0,
            )
        last_progress = -1.0

        def advance_progress(value: float) -> None:
            nonlocal last_progress
            if report_progress is not None and value > last_progress:
                report_progress(value)
                last_progress = value

        for retry_on_cpu in (False, True):
            if retry_on_cpu:
                check_cancelled and check_cancelled()
                _replan_on_cpu(plan)
                logger.info(
                    "Discrete CUDA %s conversion encountered an unsupported operation for %s; "
                    "retrying the full read on CPU.",
                    storage,
                    path.name,
                )
                admit_plan()
            result = _read_dense_payloads(
                file,
                path,
                dtype,
                plan,
                admit_plan,
                check_cancelled,
                advance_progress if report_progress is not None else None,
                logger,
            )
            if result is not None:
                return result
        raise AssertionError("CPU conversion cannot decline with an unsupported discrete CUDA operation.")


def _replan_on_cpu(plan: DenseWeightsPlan) -> None:
    cpu = torch.device("cpu")
    cpu_row_chunk = _INT8_ROW_CHUNK if plan.storage == "int8" else _CPU_ROW_CHUNK
    plan._candidates = [
        replace(
            candidate,
            row_chunk=cpu_row_chunk,
            encode_device=cpu,
            cuda_peak_bytes=0,
            int8_rotation=None,
            host_scratch_bytes=_candidate_host_scratch_bytes(
                plan.storage,
                candidate.shape,
                candidate.source_bytes,
                cpu_row_chunk,
                cpu,
                candidate_unified=False,
            ),
        )
        if candidate.encode_device.type == "cuda"
        else candidate
        for candidate in plan._candidates
    ]
    plan._max_encoder_scratch = max(candidate.host_scratch_bytes for candidate in plan._candidates)


def _read_dense_payloads(
    file: Any,
    path: Path,
    dtype: torch.dtype,
    plan: DenseWeightsPlan,
    admit_plan: Callable[[set[str]], int],
    check_cancelled: Callable[[], None] | None,
    report_progress: Callable[[float], None] | None,
    logger: Logger,
) -> DenseWeights | None:
    # Returning None drops the partial read before another plan is admitted.
    storage = plan.storage
    candidate_by_key = {candidate.output_key: candidate for candidate in plan._candidates}
    normalized_sd: dict[str, torch.Tensor] = {}
    payloads: dict[str, NVFP4Payload] = {}
    generated_fp8: set[str] = set()
    dense_fallbacks: set[str] = set()
    fallback_reasons: dict[str, int] = {}
    track_progress = report_progress is not None
    total_read_bytes = sum(plan._raw_tensors[key].storage_bytes for key in plan._by_raw) if track_progress else 1
    total_encode_elements = sum(math.prod(candidate.shape) for candidate in plan._candidates) if track_progress else 1
    read_bytes = 0
    encoded_elements = 0

    in_callback = False

    def report(value: float) -> None:
        nonlocal in_callback
        if report_progress is not None:
            in_callback = True
            report_progress(max(0.0, min(0.85, value)))
            in_callback = False

    def check_encoding_cancelled() -> None:
        nonlocal in_callback
        if check_cancelled is not None:
            in_callback = True
            check_cancelled()
            in_callback = False

    encoding_cancelled = check_encoding_cancelled if check_cancelled is not None else None

    def completed_progress() -> float:
        return 0.4 * read_bytes / max(total_read_bytes, 1) + 0.45 * encoded_elements / max(total_encode_elements, 1)

    for raw_key, outputs in plan._by_raw.items():
        check_cancelled and check_cancelled()
        raw_tensor = file.get_tensor(raw_key)
        raw_metadata = plan._raw_tensors[raw_key]
        if track_progress:
            read_bytes += raw_metadata.storage_bytes
            report(completed_progress())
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
                        retained_views[output.key] = value if value.is_contiguous() else value.contiguous()
                        continue

                    candidate_elements = math.prod(candidate.shape)

                    candidate_progress = None
                    if track_progress:

                        def candidate_progress(fraction: float, candidate_elements: int = candidate_elements) -> None:
                            progress_value = completed_progress() + 0.45 * candidate_elements * fraction / max(
                                total_encode_elements, 1
                            )
                            report(progress_value)

                        candidate_progress(0.0)
                    if storage == "nvfp4":
                        payload = _encode_candidate(value, candidate, check_cancelled, candidate_progress)
                        decoded_fits = _decoded_fits_dtype(payload, dtype, check_cancelled)
                        fallback_reason = f"decoded values do not fit {dtype}"
                    else:
                        try:
                            if storage == "fp8_invokeai":
                                encoded_fp8 = _encode_scaled_fp8_weight(
                                    value,
                                    candidate.path,
                                    dtype,
                                    candidate.row_chunk,
                                    candidate.encode_device,
                                    encoding_cancelled,
                                    candidate_progress,
                                )
                                decoded_fits = encoded_fp8 is not None
                                fallback_reason = f"decoded values do not fit {dtype}"
                            else:
                                encoded_int8 = _encode_int8_weight(
                                    value,
                                    candidate.path,
                                    dtype,
                                    candidate.row_chunk,
                                    encoding_cancelled,
                                    candidate_progress,
                                    encode_device=candidate.encode_device,
                                    rotation_strategy=candidate.int8_rotation,
                                )
                                decoded_fits = encoded_int8 is not None
                                fallback_reason = f"the FP32 rotation overflowed or decoded values do not fit {dtype}"
                        except RuntimeError as error:
                            if (
                                in_callback
                                or candidate.encode_device.type != "cuda"
                                or not _is_unsupported_cuda_error(error)
                                or not is_discrete_cuda_build()
                            ):
                                raise
                            return None
                    if track_progress:
                        encoded_elements += candidate_elements
                    if not decoded_fits:
                        if not _dense_cast_fits_dtype(value, dtype, check_cancelled):
                            raise ValueError(
                                f"{storage} layer '{candidate.path}': {fallback_reason}, and the dense alternative "
                                "would also cast to non-finite values."
                            )
                        if storage == "nvfp4":
                            del payload
                        elif storage == "int8":
                            del encoded_int8
                        fallback_reasons[fallback_reason] = fallback_reasons.get(fallback_reason, 0) + 1
                        dense_fallbacks.add(output.key)
                        admit_plan(dense_fallbacks)
                        retained_views[output.key] = value.clone()
                        continue
                    if storage == "nvfp4":
                        payloads[candidate.path] = payload
                    elif storage == "fp8_invokeai":
                        assert encoded_fp8 is not None
                        codes, scale = encoded_fp8
                        normalized_sd[output.key] = codes
                        normalized_sd[f"{candidate.path}.weight_scale"] = scale
                        generated_fp8.add(candidate.path)
                    else:
                        assert encoded_int8 is not None
                        normalized_sd[output.key] = encoded_int8.weight
                        normalized_sd[f"{candidate.path}.weight_scale"] = encoded_int8.weight_scale
                        normalized_sd[f"{candidate.path}.comfy_quant"] = torch.tensor(
                            list(_INT8_MARKER_BYTES), dtype=torch.uint8
                        )
                finally:
                    del value
            normalized_sd.update(retained_views)
        finally:
            del retained_views, raw_tensor
    plan._converted_meta.clear()
    if track_progress:
        report(0.85)
    skipped_count = sum(plan._skipped.values())
    details = []
    if plan._skipped:
        details.append("skipped " + ", ".join(f"{reason}={count}" for reason, count in sorted(plan._skipped.items())))
    if fallback_reasons:
        details.append(
            "retaining the dense source after fallback "
            + ", ".join(f"{reason}={count}" for reason, count in sorted(fallback_reasons.items()))
        )
    detail = "; ".join(details)
    logger.info(
        "Dense storage request '%s' for %s encoded %d linear(s), fell back %d, skipped %d target linear(s)%s.",
        storage,
        path.name,
        len(candidate_by_key) - len(dense_fallbacks),
        len(dense_fallbacks),
        skipped_count,
        f"; {detail}" if detail else "",
    )
    return DenseWeights(normalized_sd, payloads, frozenset(generated_fp8))


def _has_quantization_hints(
    raw_keys: list[str],
    metadata: Mapping[str, Any],
    selected: Mapping[str, str],
    output_views: Mapping[str, _OutputView],
    check_cancelled: Callable[[], None] | None = None,
) -> bool:
    selected_paths = set()

    def add_layer_path(key: str) -> None:
        if key.endswith(".weight"):
            path = key[: -len(".weight")]
        else:
            path = None
            for suffix in _QUANTIZATION_SUFFIXES:
                if key.endswith(suffix):
                    path = key[: -len(suffix)]
                    break
        if path:
            path = _normalize_layer_path(path)
            selected_paths.add(path)

    for normalized_key, raw_key in selected.items():
        check_cancelled and check_cancelled()
        add_layer_path(normalized_key)
        add_layer_path(raw_key)
    for output_key in output_views:
        add_layer_path(output_key)

    for key in raw_keys:
        check_cancelled and check_cancelled()
        for suffix in _QUANTIZATION_SUFFIXES:
            if key.endswith(suffix) and _normalize_layer_path(key[: -len(suffix)]) in selected_paths:
                return True

    for key, value in metadata.items():
        check_cancelled and check_cancelled()
        if key == QUANT_METADATA_KEY:
            layers = parse_quantization_metadata(metadata)
            if not layers:
                return True
            for path in layers:
                if not isinstance(path, str):
                    return True
                normalized_path = _normalize_layer_path(path)
                if normalized_path in selected_paths:
                    return True
            continue

        if not isinstance(key, str):
            return True
        folded_key = key.casefold()
        if folded_key == _FULL_PRECISION_MATMUL_HINT:
            if _is_true_or_malformed_hint(value):
                return True
            continue
        if folded_key.endswith(f".{_FULL_PRECISION_MATMUL_HINT}"):
            layer_path = key[: -(len(_FULL_PRECISION_MATMUL_HINT) + 1)]
            if not layer_path:
                return True
            if _normalize_layer_path(layer_path) in selected_paths and _is_true_or_malformed_hint(value):
                return True
            continue
        if _FULL_PRECISION_MATMUL_HINT in folded_key or _FULL_PRECISION_MATMUL_HINT in str(value).casefold():
            # Unknown key/value encodings cannot be scoped safely. Preserve producer intent by
            # declining, while valid per-layer hints in _quantization_metadata are matched above.
            return True
        if "quant" in folded_key:
            return True
    return False


def _is_true_or_malformed_hint(value: Any) -> bool:
    """Treat an affirmative or unreadable producer precision hint as a dense-conversion blocker."""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"false", "0", "no", "off"}:
        return False
    return True


def _normalize_layer_path(path: str) -> str:
    for prefix in TRANSFORMER_KEY_PREFIXES:
        if path.startswith(prefix):
            return path[len(prefix) :]
    return path


def _map_output_views(
    converted_meta: dict[str, Any],
    source_meta: Mapping[str, tuple[str, int]],
    raw_tensors: Mapping[str, _RawTensor],
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, _OutputView] | None:
    sources_by_storage = {storage_id: (raw_key, raw_tensors[raw_key]) for raw_key, storage_id in source_meta.values()}
    outputs: dict[str, _OutputView] = {}
    for key, tensor in converted_meta.items():
        check_cancelled and check_cancelled()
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
    storage: DenseStorage,
    compute_dtype: torch.dtype,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[list[_Candidate], dict[str, int]]:
    if not targets:
        return [], {}

    skipped: dict[str, int] = {}

    def record_skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    modules = list(model.named_modules(remove_duplicate=False))
    module_names: dict[int, list[str]] = {}
    model_weight_ranges: dict[int, list[tuple[str, int, int]]] = {}
    for path, module in modules:
        check_cancelled and check_cancelled()
        module_names.setdefault(id(module), []).append(path)
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.numel():
            start, end = _storage_bounds(weight)
            storage_id = weight.untyped_storage()._cdata
            model_weight_ranges.setdefault(storage_id, []).append((path, start, end))

    cuda_free, unified = conversion_driver_free(device) if storage == "nvfp4" else (None, False)
    eligible: dict[str, tuple[str, str, torch.nn.Linear]] = {}
    for path, module in modules:
        check_cancelled and check_cancelled()
        if not path or not isinstance(module, torch.nn.Linear) or not (set(path.split(".")) & targets):
            continue
        weight_key = f"{path}.weight"
        view = output_views.get(weight_key)
        if view is None:
            record_skip("missing mapped weights")
            continue
        if any(pattern in weight_key for pattern in patterns):
            record_skip("protected paths")
            continue
        if not view.contiguous or view.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            record_skip("unsupported layout or dtype")
            continue
        if len(view.shape) != 2:
            record_skip("unsupported dimensions")
            continue
        rows, cols = view.shape
        if rows <= 0 or cols <= 0 or tuple(module.weight.shape) != view.shape:
            record_skip("unsupported dimensions")
            continue
        if storage == "nvfp4" and (rows % 128 or cols % 64):
            record_skip("unsupported NVFP4 dimensions")
            continue
        if storage in ("fp8_invokeai", "int8") and (
            view.dtype not in (torch.float16, torch.bfloat16) or compute_dtype not in (torch.float16, torch.bfloat16)
        ):
            record_skip("requires FP16 or BF16 source and compute dtype")
            continue
        if storage == "int8" and cols % CONVROT_GROUP_SIZE:
            record_skip(f"input width is not divisible by {CONVROT_GROUP_SIZE}")
            continue
        bias_view = output_views.get(f"{path}.bias")
        if (bias_view is None) != (module.bias is None):
            record_skip("bias mismatch")
            continue
        if bias_view is not None and tuple(module.bias.shape) != bias_view.shape:
            record_skip("bias shape mismatch")
            continue
        if len(module_names[id(module)]) != 1:
            record_skip("shared module aliases")
            continue
        model_weight = module.weight
        model_storage = model_weight.untyped_storage()._cdata
        model_start, model_end = _storage_bounds(model_weight)
        if any(
            other_path != path and model_start < other_end and other_start < model_end
            for other_path, other_start, other_end in model_weight_ranges.get(model_storage, ())
        ):
            record_skip("shared parameter storage")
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

    for path in overlapping_paths:
        del eligible[path]
        record_skip("overlapping source views")

    fp8_cuda_free = None
    fp8_cuda_paths: set[str] = set()
    int8_cuda_plans: dict[str, tuple[int, int]] = {}
    int8_rotation = None
    dedicated = False
    if storage in ("fp8_invokeai", "int8") and device.type == "cuda" and compute_dtype is torch.bfloat16:
        bf16_views = {
            path: output_views[weight_key]
            for path, (weight_key, _raw_key, _module) in eligible.items()
            if output_views[weight_key].dtype is torch.bfloat16
        }
        if bf16_views:
            dedicated = is_discrete_cuda_build()
            if storage == "int8" and len(bf16_views) == len(eligible):
                int8_cuda_plans = _plan_int8_cuda(bf16_views, device, dedicated, check_cancelled)
                if dedicated and int8_cuda_plans:
                    if device.index is None:
                        device = torch.device("cuda", torch.cuda.current_device())
                    check_cancelled and check_cancelled()
                    int8_rotation = detect_int8_rotation()
                    if int8_rotation is not None and _discrete_cuda_parity(
                        device, storage, int8_rotation, check_cancelled
                    ):
                        cuda_free = _cuda_conversion_memory_free(device, storage, dedicated)
                        required_free = max(_cuda_headroom(peak) for _, peak in int8_cuda_plans.values())
                        if cuda_free is None or cuda_free < required_free:
                            int8_rotation = None
                    else:
                        int8_rotation = None
                    if int8_rotation is None:
                        int8_cuda_plans.clear()
            elif storage == "fp8_invokeai":
                minimum = _FP8_DISCRETE_MIN_SOURCE_BYTES if dedicated else 0
                for path, view in bf16_views.items():
                    check_cancelled and check_cancelled()
                    if (
                        minimum < view.end - view.start <= _CUDA_STAGING_BYTES
                        and _fp8_cuda_row_chunk(view.shape[1]) > 0
                    ):
                        fp8_cuda_paths.add(path)
                if fp8_cuda_paths:
                    fp8_cuda_free = _cuda_conversion_memory_free(device, storage, dedicated)
                if (
                    dedicated
                    and fp8_cuda_free is not None
                    and any(
                        _fp8_encoding_plan(device, view.end - view.start, view.shape, fp8_cuda_free)[1] == device
                        for path, view in bf16_views.items()
                        if path in fp8_cuda_paths
                    )
                ):
                    if device.index is None:
                        device = torch.device("cuda", torch.cuda.current_device())
                    fp8_cuda_free = (
                        _cuda_conversion_memory_free(device, storage, dedicated)
                        if _discrete_cuda_parity(device, storage, None, check_cancelled)
                        else None
                    )

    plans: list[_Candidate] = []
    for path, (weight_key, raw_key, _module) in eligible.items():
        check_cancelled and check_cancelled()
        view = output_views[weight_key]
        rows, cols = view.shape
        source_bytes = rows * cols * view.dtype.itemsize
        cuda_peak = 0
        if storage == "nvfp4":
            row_chunk, encode_device = _encoding_plan(device, source_bytes, view.shape, cuda_free)
        elif storage == "int8":
            if int8_cuda_plans:
                row_chunk, cuda_peak = int8_cuda_plans[path]
                encode_device = device
            else:
                row_chunk, encode_device = _INT8_ROW_CHUNK, torch.device("cpu")
        elif path in fp8_cuda_paths:
            row_chunk, encode_device = _fp8_encoding_plan(device, source_bytes, view.shape, fp8_cuda_free)
            if encode_device.type == "cuda":
                cuda_peak = _fp8_cuda_peak_bytes(source_bytes, view.shape, row_chunk)
        else:
            row_chunk, encode_device = _CPU_ROW_CHUNK, torch.device("cpu")
        candidate_unified = unified or (storage in ("fp8_invokeai", "int8") and not dedicated)
        host_scratch = _candidate_host_scratch_bytes(
            storage, (rows, cols), source_bytes, row_chunk, encode_device, candidate_unified
        )
        elements = rows * cols
        plans.append(
            _Candidate(
                path=path,
                output_key=weight_key,
                raw_key=raw_key,
                shape=(rows, cols),
                source_bytes=source_bytes,
                packed_bytes=(
                    elements // 2 + elements // 16 + torch.float32.itemsize
                    if storage == "nvfp4"
                    else elements + torch.float32.itemsize
                    if storage == "fp8_invokeai"
                    else elements + rows * torch.float32.itemsize + len(_INT8_MARKER_BYTES)
                ),
                row_chunk=row_chunk,
                encode_device=encode_device,
                host_scratch_bytes=host_scratch,
                cuda_peak_bytes=cuda_peak,
                int8_rotation=int8_rotation,
            )
        )
    return plans, skipped


def _candidate_host_scratch_bytes(
    storage: DenseStorage,
    shape: tuple[int, int],
    source_bytes: int,
    row_chunk: int,
    encode_device: torch.device,
    candidate_unified: bool,
) -> int:
    rows, cols = shape
    elements = rows * cols
    chunk_scratch = min(row_chunk, rows) * cols * _SCRATCH_BYTES_PER_ELEMENT
    if storage == "int8":
        chunk_scratch += CONVROT_GROUP_SIZE * CONVROT_GROUP_SIZE * torch.float32.itemsize
    arrays = elements + elements // 8 if storage == "nvfp4" else 0
    if storage == "int8" and encode_device.type == "cuda":
        if not candidate_unified:
            return _hadamard_build_peak_bytes(CONVROT_GROUP_SIZE)
        # Integrated CUDA shares the host pool. The source and CPU payload are charged separately by _admit.
        return source_bytes + elements + rows * torch.float32.itemsize + chunk_scratch
    host_scratch = arrays + chunk_scratch if encode_device.type == "cpu" or candidate_unified else 0
    if candidate_unified and encode_device.type == "cuda":
        # The reader's source and returned CPU codes are charged separately by _admit. Charge their simultaneous
        # CUDA copies and bounded encoder arrays/chunk as extra unified-memory use.
        host_scratch += source_bytes
        if storage == "fp8_invokeai":
            host_scratch += elements + torch.float32.itemsize
    return host_scratch


def _plan_int8_cuda(
    views: Mapping[str, _OutputView],
    device: torch.device,
    dedicated: bool,
    check_cancelled: Callable[[], None] | None,
) -> dict[str, tuple[int, int]]:
    plans: dict[str, tuple[int, int]] = {}
    for path, view in views.items():
        check_cancelled and check_cancelled()
        rows, cols = view.shape
        # Fixed chunks pin the reduction shape validated against CPU bytes.
        if cols in _INT8_CUDA_WIDTHS:
            row_chunk = _INT8_CUDA_ROW_CHUNK_ELEMENTS // cols
        else:
            row_chunk = _INT8_DISCRETE_ROW_CHUNKS.get((rows, cols), 0) if dedicated else 0
        source_bytes = view.end - view.start
        chunk_scratch = row_chunk * cols * _SCRATCH_BYTES_PER_ELEMENT
        if (
            not row_chunk
            or rows % row_chunk
            or source_bytes > _CUDA_STAGING_BYTES
            or chunk_scratch > _CUDA_STAGING_BYTES
        ):
            return {}
        packed_bytes = rows * (cols + torch.float32.itemsize)
        peak = source_bytes + packed_bytes
        if not dedicated:
            peak += source_bytes + packed_bytes
        peak += chunk_scratch + CONVROT_GROUP_SIZE**2 * torch.float32.itemsize
        plans[path] = (row_chunk, peak)
    required_free = max(_cuda_headroom(peak) for _, peak in plans.values())
    cuda_free = _cuda_conversion_memory_free(device, "int8", dedicated)
    return plans if cuda_free is not None and cuda_free >= required_free else {}


def _cuda_conversion_memory_free(
    device: torch.device, storage: Literal["fp8_invokeai", "int8"], dedicated: bool = False
) -> int | None:
    """Sample the selected device once for a qualified build and CUDA memory topology."""
    windows_n1x = is_windows_n1x_build()
    linux_gb10 = is_linux_gb10_build()
    if device.type != "cuda" or not (dedicated or windows_n1x or linux_gb10):
        return None
    try:
        if storage == "int8":
            matmul = torch.backends.cuda.matmul
            precision = getattr(matmul, "fp32_precision", None)
            if precision not in {"none", "ieee"} or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") not in {
                "",
                "0",
            }:
                return None
            if getattr(torch.backends.cuda.preferred_blas_library(), "name", None) != "Cublas":
                return None
        if dedicated:
            return discrete_cuda_conversion_free(device)
        name, capability, _driver = WINDOWS_N1X_DEVICE_PROFILE if windows_n1x else LINUX_GB10_DEVICE_PROFILE
        return qualified_cuda_conversion_free(
            device, name=name if linux_gb10 or storage == "int8" else None, capability=capability
        )
    except RuntimeError as error:
        if is_oom_error(error):
            raise
        if type(error) is RuntimeError and str(error) in {
            "CUDA error: device not ready",
            "CUDA error: operation not yet complete",
        }:
            return None
        raise


def _cuda_headroom(peak: int) -> int:
    return peak + max(_CUDA_HEADROOM_SLACK, peak // 4)


def _fp8_cuda_peak_bytes(source_bytes: int, shape: tuple[int, ...], row_chunk: int) -> int:
    chunk_scratch = min(row_chunk, shape[0]) * shape[1] * _SCRATCH_BYTES_PER_ELEMENT
    return source_bytes + math.prod(shape) + torch.float32.itemsize + chunk_scratch


def _fp8_cuda_row_chunk(cols: int) -> int:
    return min(_CUDA_ROW_CHUNK, _CUDA_STAGING_BYTES // (_SCRATCH_BYTES_PER_ELEMENT * cols))


def _fp8_encoding_plan(
    device: torch.device, source_bytes: int, shape: tuple[int, ...], cuda_free: int | None
) -> tuple[int, torch.device]:
    if device.type == "cuda" and source_bytes <= _CUDA_STAGING_BYTES and cuda_free is not None:
        rows_per_chunk = _fp8_cuda_row_chunk(shape[1])
        if rows_per_chunk > 0:
            device_peak = _fp8_cuda_peak_bytes(source_bytes, shape, rows_per_chunk)
            if cuda_free >= _cuda_headroom(device_peak):
                return rows_per_chunk, device
    return _CPU_ROW_CHUNK, torch.device("cpu")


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
) -> int:
    retained = [view for key, view in output_views.items() if key not in packed_keys]
    retained_cast_bytes = sum(math.prod(view.shape) * dtype.itemsize for view in retained)
    retained_storage_bytes = sum(_union_bytes(group) for group in _views_by_raw(retained).values())
    final_output_bytes = packed_bytes + max(retained_cast_bytes, retained_storage_bytes)
    host_peak = final_output_bytes + largest_source_bytes + max_encoder_scratch
    reserve_for_load(
        reserve,
        state_dict,
        dtype,
        keep_fp8=False,
        model=model,
        fp8_layers={},
        nvfp4_payloads={},
        skip_patterns=patterns,
        extra_host_bytes=host_peak,
        folded_keys=packed_keys,
        folded_output_bytes=packed_bytes,
    )
    return host_peak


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


def _views_overlap(views: list[_OutputView]) -> bool:
    intervals = sorted((view.start, view.end) for view in views if view.end > view.start)
    end = 0
    for start, stop in intervals:
        if start < end:
            return True
        end = stop
    return False


def _storage_bounds(tensor: torch.Tensor) -> tuple[int, int]:
    start = tensor.storage_offset() * tensor.element_size()
    if not tensor.numel():
        return start, start
    last = tensor.storage_offset() + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return start, (last + 1) * tensor.element_size()


def _encode_candidate(
    weight: torch.Tensor,
    candidate: _Candidate,
    check_cancelled: Callable[[], None] | None = None,
    report_progress: Callable[[float], None] | None = None,
) -> NVFP4Payload:
    source = weight if weight.device == candidate.encode_device else weight.to(candidate.encode_device)
    try:
        payload = quantize_dense_to_nvfp4(
            source,
            candidate.path,
            row_chunk=candidate.row_chunk,
            check_cancelled=check_cancelled,
            report_progress=report_progress,
        )
        return NVFP4Payload(
            weight=payload.weight.to(device="cpu"),
            weight_scale=payload.weight_scale.to(device="cpu"),
            weight_scale_2=payload.weight_scale_2.to(device="cpu"),
        )
    finally:
        if source is not weight:
            del source


def _encode_scaled_fp8(
    weight: torch.Tensor,
    path: str,
    compute_dtype: torch.dtype,
    row_chunk: int,
    encode_device: torch.device,
    check_cancelled: Callable[[], None] | None = None,
    report_progress: Callable[[float], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Encode one matrix with a tensorwise FP32 scale, rereading only bounded row chunks."""
    if weight.ndim != 2 or row_chunk <= 0:
        raise ValueError(f"fp8_invokeai layer '{path}' must be a matrix with a positive row chunk.")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"fp8_invokeai layer '{path}' has unsupported source dtype {weight.dtype}.")

    source = weight if weight.device == encode_device else weight.to(encode_device)
    try:
        peak = torch.zeros((), dtype=torch.float32, device=source.device)
        with torch.autocast(device_type=source.device.type, enabled=False):
            chunks = math.ceil(source.shape[0] / row_chunk)
            for index, start in enumerate(range(0, source.shape[0], row_chunk)):
                check_cancelled and check_cancelled()
                stop = min(start + row_chunk, source.shape[0])
                values = source[start:stop].to(torch.float32)
                if not bool(torch.isfinite(values).all().item()):
                    raise ValueError(f"fp8_invokeai layer '{path}' contains non-finite source weights.")
                peak = torch.maximum(peak, values.abs().amax())
                del values
                report_progress and report_progress(0.5 * (index + 1) / chunks)

            maximum = float(peak.item())
            scale_value = 1.0 if maximum == 0.0 else max(maximum / 448.0, torch.finfo(torch.float32).tiny)
            if not math.isfinite(scale_value):
                raise ValueError(f"fp8_invokeai layer '{path}' produced a non-finite scale.")
            scale = torch.tensor(scale_value, dtype=torch.float32, device=source.device)
            codes = torch.empty(source.shape, dtype=FP8_DTYPE, device=source.device)
            for index, start in enumerate(range(0, source.shape[0], row_chunk)):
                check_cancelled and check_cancelled()
                stop = min(start + row_chunk, source.shape[0])
                values = source[start:stop].to(torch.float32)
                encoded = (values / scale).clamp(-448.0, 448.0).to(FP8_DTYPE)
                decoded = encoded.to(torch.float32) * scale
                if not bool(torch.isfinite(encoded.to(torch.float32)).all().item()):
                    raise ValueError(f"fp8_invokeai layer '{path}' produced non-finite E4M3FN codes.")
                if not bool(torch.isfinite(decoded.to(compute_dtype)).all().item()):
                    del values, encoded, decoded, codes, scale, peak
                    return None
                codes[start:stop].copy_(encoded)
                del values, encoded, decoded
                report_progress and report_progress(0.5 + 0.5 * (index + 1) / chunks)

            if codes.device.type == "cuda" and is_linux_gb10_build():
                # Touch CPU pages before the large GB10 D2H copy to avoid memory-migration stalls.
                cpu_codes = torch.zeros_like(codes, device="cpu").copy_(codes)
            else:
                cpu_codes = codes.to(device="cpu")
            return cpu_codes, scale.reshape(()).to(device="cpu")
    finally:
        if source is not weight:
            del source


# The reader's layer observer does not count the parity fixture as a model layer.
_encode_scaled_fp8_weight = _encode_scaled_fp8


def _discrete_cuda_parity(
    device: torch.device,
    storage: Literal["fp8_invokeai", "int8"],
    rotation: Int8Rotation | None,
    check_cancelled: Callable[[], None] | None,
) -> bool:
    check_cancelled and check_cancelled()
    cpu_settings = int8_cpu_matmul_settings() if rotation is not None else None
    if storage == "int8" and cpu_settings is None:
        return False
    passed = _probe_discrete_cuda_parity(device, storage, rotation, cpu_settings)
    check_cancelled and check_cancelled()
    return passed


@lru_cache(maxsize=16)
@torch.no_grad()
def _probe_discrete_cuda_parity(
    device: torch.device,
    storage: Literal["fp8_invokeai", "int8"],
    rotation: Int8Rotation | None,
    _cpu_settings: tuple[int, bool, bool, bool, tuple[str, ...]] | None,
) -> bool:
    cpu = torch.device("cpu")
    try:
        if storage == "fp8_invokeai":
            # Scale 2 exposes a halfway rounding case and both zero signs.
            weight = torch.tensor(
                [[896.0, -896.0, 2.125, -2.125], [0.0, -0.0, 0.00390625, -0.00390625]],
                dtype=torch.bfloat16,
                device=cpu,
            ).repeat(128, 64)
            expected = _encode_scaled_fp8(weight, "parity probe", torch.bfloat16, _CPU_ROW_CHUNK, cpu)
            actual = _encode_scaled_fp8(weight, "parity probe", torch.bfloat16, _CUDA_ROW_CHUNK, device)
            return (
                expected is not None
                and actual is not None
                and torch.equal(expected[0].view(torch.uint8), actual[0].view(torch.uint8))
                and torch.equal(expected[1].view(torch.int32), actual[1].view(torch.int32))
            )

        assert rotation is not None
        # The first code is 2 for the full FP32 sum and 3 for the separate half sums.
        weight = torch.zeros((4, CONVROT_GROUP_SIZE), dtype=torch.bfloat16, device=cpu)
        weight[0, [0, 128, 129, 130]] = torch.tensor([1032, 2**-14, -996, 4], dtype=weight.dtype, device=cpu)
        weight[1] = -weight[0]
        weight[2, 0] = 17
        # Repeat one CPU chunk to reach a validated CUDA chunk without repeating reference work.
        cols = 2048
        cuda_rows = _INT8_CUDA_ROW_CHUNK_ELEMENTS // cols
        repeats = cuda_rows // _INT8_ROW_CHUNK
        weight = weight.repeat(_INT8_ROW_CHUNK // weight.shape[0], cols // CONVROT_GROUP_SIZE)
        expected_int8 = quantize_dense_to_int8convrot(weight, "parity probe", row_chunk=_INT8_ROW_CHUNK)
        actual_int8 = quantize_dense_to_int8convrot(
            weight.repeat(repeats, 1).to(device),
            "parity probe",
            row_chunk=cuda_rows,
            cuda_candidate=True,
            rotation_strategy=rotation,
        )
        return torch.equal(
            actual_int8.weight.cpu().view(repeats, *expected_int8.weight.shape),
            expected_int8.weight.expand(repeats, -1, -1),
        ) and torch.equal(
            actual_int8.weight_scale.cpu().view(repeats, *expected_int8.weight_scale.shape).view(torch.int32),
            expected_int8.weight_scale.view(torch.int32).expand(repeats, -1, -1),
        )
    except RuntimeError as error:
        if _is_unsupported_cuda_error(error):
            return False
        raise


def _is_unsupported_cuda_error(error: RuntimeError) -> bool:
    accelerator_error = getattr(torch, "AcceleratorError", None)
    if type(error) not in (RuntimeError, NotImplementedError, accelerator_error) or is_oom_error(error):
        return False
    message = str(error)
    first_line = message.partition("\n")[0]
    error_code = getattr(error, "error_code", None)
    # CUDA runtime's cudaErrorNoKernelImageForDevice and cudaErrorNotSupported.
    support_code = {
        "CUDA error: no kernel image is available for execution on the device": 209,
        "CUDA error: operation not supported": 801,
    }.get(first_line)
    return "CUDA error:" not in message.removeprefix("CUDA error: ") and (
        (support_code is not None and error_code in (None, support_code))
        or (
            error_code is None
            and first_line.startswith(
                (
                    "CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling ",
                    "CUDA error: CUBLAS_STATUS_ARCH_MISMATCH when calling ",
                )
            )
        )
    )


def _encode_int8_weight(
    weight: torch.Tensor,
    path: str,
    compute_dtype: torch.dtype,
    row_chunk: int,
    check_cancelled: Callable[[], None] | None = None,
    report_progress: Callable[[float], None] | None = None,
    *,
    encode_device: torch.device | None = None,
    rotation_strategy: Int8Rotation | None = None,
) -> Int8ConvrotPayload | None:
    target = weight.device if encode_device is None else encode_device
    source = weight if weight.device == target else weight.to(target)
    try:
        try:
            payload = quantize_dense_to_int8convrot(
                source,
                path,
                row_chunk=row_chunk,
                check_cancelled=check_cancelled,
                report_progress=report_progress,
                cuda_candidate=target.type == "cuda",
                rotation_strategy=rotation_strategy or Int8Rotation.FULL,
            )
        except ValueError as error:
            if "finite weights of extreme magnitude overflow the fp32 rotation" not in str(error):
                raise
            return None
        with torch.autocast(device_type=payload.weight.device.type, enabled=False):
            decoded_fits = _int8_decoded_fits_dtype(payload, compute_dtype, row_chunk, check_cancelled)
        if not decoded_fits:
            del payload
            return None
        if payload.weight.device.type == "cuda" and is_linux_gb10_build():
            # Touch unified-memory CPU pages before the large D2H copies.
            cpu_weight = torch.zeros_like(payload.weight, device="cpu").copy_(payload.weight)
            cpu_scale = torch.zeros_like(payload.weight_scale, device="cpu").copy_(payload.weight_scale)
            del payload
            return Int8ConvrotPayload(weight=cpu_weight, weight_scale=cpu_scale)
        if payload.weight.device.type != "cpu":
            cpu_weight = payload.weight.to(device="cpu")
            cpu_scale = payload.weight_scale.to(device="cpu")
            del payload
            return Int8ConvrotPayload(weight=cpu_weight, weight_scale=cpu_scale)
        return payload
    finally:
        if source is not weight:
            del source


def _int8_decoded_fits_dtype(
    payload: Int8ConvrotPayload,
    dtype: torch.dtype,
    row_chunk: int,
    check_cancelled: Callable[[], None] | None = None,
) -> bool:
    for start in range(0, payload.out_features, row_chunk):
        check_cancelled and check_cancelled()
        stop = min(start + row_chunk, payload.out_features)
        if dtype is torch.bfloat16:
            # The runtime casts both codes and scales to BF16 before the multiply. Keep that rounding here,
            # then use FP32 accumulation so admission checks remain safe on CPUs without BF16 GEMM support.
            decoded = payload.weight[start:stop].to(dtype)
            _scale_weight_in_place(decoded, payload.weight_scale[start:stop])
            rotated = decoded.float()
            del decoded
            hadamard = shared_regular_hadamard(CONVROT_GROUP_SIZE, payload.weight.device, torch.float32)
            decoded = (rotated.view(stop - start, -1, CONVROT_GROUP_SIZE) @ hadamard).view(stop - start, -1)
            del rotated
            decoded = decoded.to(dtype)
        else:
            decoded = dequantize_convrot_weight(
                payload.weight[start:stop], payload.weight_scale[start:stop], True, dtype
            )
        finite = bool(torch.isfinite(decoded).all().item())
        del decoded
        if not finite:
            return False
    return True


def _decoded_fits_dtype(
    payload: NVFP4Payload, dtype: torch.dtype, check_cancelled: Callable[[], None] | None = None
) -> bool:
    try:
        maximum = torch.finfo(dtype).max
    except TypeError:
        maximum = 0.0
    # The greatest E4M3FN scale is 448 and the greatest E2M1 code is 6, bounding decode by g * 2688.
    bound = payload.weight_scale_2.float().reshape(()).mul(2688.0)
    if bool(torch.isfinite(bound).item()) and float(bound) < maximum * 0.9:
        return True
    for start in range(0, payload.out_features, 128):
        check_cancelled and check_cancelled()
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


def _dense_cast_fits_dtype(
    weight: torch.Tensor, dtype: torch.dtype, check_cancelled: Callable[[], None] | None = None
) -> bool:
    for start in range(0, weight.shape[0], _CPU_ROW_CHUNK):
        check_cancelled and check_cancelled()
        cast = weight[start : start + _CPU_ROW_CHUNK].to(dtype)
        finite = bool(torch.isfinite(cast).all().item())
        del cast
        if not finite:
            return False
    return True
