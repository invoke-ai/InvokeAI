"""The quantized single-file load sequence, owned in one place.

A single-file checkpoint reaches a family loader as one state dict carrying up to three side channels: int8/int4
convrot markers, scaled-fp8 scales and nvfp4 packed payloads. Taking it into a module is a sequence whose order is
the contract, and each step's reason lives in the helper it calls:

``SingleFileCheckpoint.recover`` checks or pops nvfp4 payloads, converts keys to the model's, reads int8 markers,
refuses unmarked int8 weights, decides the scheme and recovers fp8 scales. Recovery enforces the family's declared
formats before installation. Families can check their own checkpoint layout in the conversion hook and model
completeness in the load hook.

``SingleFileCheckpoint.install`` reserves RAM, folds or keeps quantized weights, casts, installs packed layers,
loads the model, drops the state dict's references and attaches scales.

The family keeps what is its own: reading the file, its key conversion (a ``KeyConversion`` that carries the side
channel), building the model, its ``load_state_dict`` policy and its log lines. ``reserve`` and ``load`` are callables
so this package keeps no import edge into the model cache.
"""

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from logging import Logger
from types import MappingProxyType
from typing import Any

import torch

from invokeai.backend.quantization.dense_decode import (
    cast_dense_aliases,
    finite_check_scratch_bytes,
    require_finite_dense_weight,
    tensor_view_key,
)
from invokeai.backend.quantization.fp8_scaled import (
    FP8_DTYPE,
    FP8_WEIGHT_DTYPES,
    INVOKEAI_GENERATED_FP8_HINT,
    Fp8ScaledLayer,
    admit_fp8_scale_extraction,
    attach_fp8_scales,
    cast_state_dict,
    dequantize_fp8_scaled,
    dequantize_generated_fp8_weight,
    extract_comfy_quant_hints,
    extract_fp8_scaled_layers,
    full_precision_hints_respected,
    is_scale_metadata_key,
    iter_weight_scale_pairs,
    reject_quantized_side_channel,
    split_fp8_scaled_layers,
    survives_split_and_cast,
    warn_on_unattached_scales,
)
from invokeai.backend.quantization.int8_convrot import (
    drop_unconsumed_quantization_sidecars,
    extract_int8_convrot_markers,
    install_int8_convrot_layers,
    reject_unmarked_int8_weights,
)
from invokeai.backend.quantization.load_plan import reserve_for_load
from invokeai.backend.quantization.nvfp4 import (
    NVFP4Payload,
    install_nvfp4_layers,
    pop_nvfp4_layers,
    predict_nvfp4_install_host_size,
    predict_nvfp4_install_size,
    reject_unsupported_nvfp4_layers,
    validate_dense_nvfp4_layers,
)
from invokeai.backend.util.ram import HostMemoryReserver


@dataclass(frozen=True)
class KeyConversion:
    """The family's checkpoint-to-model key conversion. It carries the side channel itself.

    ``state_dict`` returns the converted dict with every ``.comfy_quant``, weight scale and input scale beside the
    weight it belongs to, split with it where a fused projection is split. It runs first, so ``layers`` and
    ``payloads`` may read what it recorded. ``layers`` re-keys per-layer header entries the same way, one-to-many where
    the conversion splits, and may drop entries the family never reads. ``payloads`` re-keys, splits or otherwise
    transforms the nvfp4 payloads popped before the conversion; it is None only for a family that does not decode
    nvfp4.
    """

    state_dict: Callable[[dict[str, Any]], dict[str, Any]]
    layers: Callable[[Mapping[str, Any]], dict[str, Any]]
    payloads: Callable[[dict[str, NVFP4Payload]], dict[str, NVFP4Payload]] | None


@dataclass(frozen=True, eq=False)
class InstalledCheckpoint:
    """What ``SingleFileCheckpoint.install`` left in the model, for the family's log lines."""

    int8_layers: dict[str, dict[str, Any]]  # markers of the layers that stayed int8/int4
    int8_marked: int  # layers the file marked; non-zero means the int8 scheme
    fp8_layers: dict[str, Fp8ScaledLayer]  # scaled layers that stayed fp8
    fp8_attached: int
    fp8_kept: int  # `cast_state_dict`'s count of tensors left fp8, raw and scaled
    nvfp4_packed: int
    nvfp4_marked: int  # nvfp4 layers handed to the install


def _replace_contents(sd: dict[str, Any], contents: dict[str, Any]) -> None:
    """Make ``sd`` hold ``contents``, in place, so the caller's reference to the dict it read pins nothing."""
    if contents is sd:
        return
    sd.clear()
    sd.update(contents)


def _merge_fp8_layer_hints(sd: dict[str, Any], header_layers: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Merge header fields over per-tensor FP8 hints without discarding fields the header omits."""
    hints = extract_comfy_quant_hints(sd)
    for path, header_hint in header_layers.items():
        if isinstance(header_hint, Mapping):
            hints.setdefault(path, {}).update(header_hint)
    return hints


def _fp8_dense_aliases(
    sd: Mapping[str, Any], paths: Iterable[str], layers: Mapping[str, Fp8ScaledLayer], architecture: str
) -> dict[str, str]:
    """Map exact shared FP8 weight views to one path, rejecting conflicting scale ownership."""
    groups: dict[tuple[Any, ...], list[str]] = {}
    for path in paths:
        weight = sd.get(f"{path}.weight")
        if isinstance(weight, torch.Tensor):
            groups.setdefault(tensor_view_key(weight), []).append(path)
    aliases = {path: path for paths in groups.values() for path in paths}
    layer_order = {path: index for index, path in enumerate(layers)}
    for paths in groups.values():
        if len(paths) < 2:
            continue
        scaled = [path for path in paths if path in layers]
        if scaled and len(scaled) != len(paths):
            raise ValueError(
                f"{architecture} Dense cannot preserve aliased FP8 weight '{paths[0]}' because its aliases do not "
                "share the same scale representation."
            )
        if scaled:
            scale_key = tensor_view_key(layers[paths[0]].weight_scale)
            if any(tensor_view_key(layers[path].weight_scale) != scale_key for path in paths[1:]):
                raise ValueError(
                    f"{architecture} Dense cannot preserve aliased FP8 weight '{paths[0]}' because its aliases "
                    "have different scale storage."
                )
            representative = min(scaled, key=layer_order.__getitem__)
        else:
            representative = paths[0]
        for path in paths:
            aliases[path] = representative
    return aliases


def _fold_fp8_layers_in_order(
    state_dict: dict[str, Any],
    layers: dict[str, Fp8ScaledLayer],
    dtype: torch.dtype,
    generated_fp8: frozenset[str],
    aliases: Mapping[str, str] | None = None,
) -> None:
    """Fold ordered FP8 layers, batching ordinary layers between generated bounded decodes."""
    alias_groups: dict[str, list[str]] = {}
    for path in layers:
        representative = aliases.get(path, path) if aliases is not None else path
        alias_groups.setdefault(representative, []).append(path)

    ordinary_run: dict[str, Fp8ScaledLayer] = {}

    def flush_ordinary_run() -> None:
        if ordinary_run:
            dequantize_fp8_scaled(state_dict, ordinary_run, dtype)
            ordinary_run.clear()

    for representative, group in alias_groups.items():
        is_generated = any(path in generated_fp8 for path in group)
        if is_generated:
            flush_ordinary_run()
            layer = layers.pop(representative)
            weight_key = f"{representative}.weight"
            state_dict[weight_key] = dequantize_generated_fp8_weight(state_dict[weight_key], layer.weight_scale, dtype)
            for alias in group:
                if alias != representative:
                    state_dict[f"{alias}.weight"] = state_dict[weight_key]
                    layers.pop(alias)
            del layer
        elif len(group) == 1:
            ordinary_run[representative] = layers.pop(representative)
        else:
            flush_ordinary_run()
            layer = layers.pop(representative)
            dequantize_fp8_scaled(state_dict, {representative: layer}, dtype)
            for alias in group:
                if alias != representative:
                    state_dict[f"{alias}.weight"] = state_dict[f"{representative}.weight"]
                    layers.pop(alias)
            del layer
    flush_ordinary_run()
    layers.clear()


class SingleFileCheckpoint:
    """A single-file state dict with its quantization side channels recovered, on its way into a module.

    Built only by :meth:`recover` and installed once. ``state_dict`` is the dict the family read, mutated in place
    throughout and in the model's key space after :meth:`recover`; families read it (architecture, norms) and may add
    dense entries to it between the two stages. ``int8_layers`` and ``fp8_layers`` are read-only: dropping one without
    its weight would install the weight unscaled. ``nvfp4_payloads`` may be narrowed, since a payload carries its own
    weight and a dropped one is simply not loaded.
    """

    state_dict: dict[str, Any]  # dense remainder (+ int8 payloads with their scales, + fp8 weights)
    nvfp4_payloads: dict[str, NVFP4Payload]
    _int8_layers: dict[str, dict[str, Any]]
    _fp8_layers: dict[str, Fp8ScaledLayer]
    _fp8_plain_hints: dict[str, bool]
    _generated_fp8: frozenset[str]
    _what: str
    _installed: bool

    def __init__(self) -> None:
        raise TypeError("SingleFileCheckpoint is built by SingleFileCheckpoint.recover(...)")

    @property
    def int8_layers(self) -> Mapping[str, Mapping[str, Any]]:
        """int8/int4 markers by layer path; non-empty means the int8 scheme."""
        return MappingProxyType(self._int8_layers)

    @property
    def fp8_layers(self) -> Mapping[str, Fp8ScaledLayer]:
        """Recovered fp8 scales by layer path; empty in the int8 scheme."""
        return MappingProxyType(self._fp8_layers)

    def legacy_fp8_remainder_blockers(self, *, consumed_by: torch.nn.Module | None = None) -> tuple[str, ...]:
        """Source formats that prevent using the legacy FP8 remainder path for this checkpoint."""

        def is_consumed(path: str) -> bool:
            if consumed_by is None:
                return True
            try:
                consumed_by.get_submodule(path)
            except AttributeError:
                return False
            return True

        blockers: list[str] = []
        if any(is_consumed(path) for path in self._int8_layers):
            blockers.append("INT8/INT4")
        if any(is_consumed(path) for path in self._fp8_layers):
            blockers.append("scaled FP8")
        scaled_paths = set(self._fp8_layers)
        if any(
            isinstance(key, str)
            and key.endswith(".weight")
            and key[: -len(".weight")] not in scaled_paths
            and is_consumed(key[: -len(".weight")])
            and getattr(value, "dtype", None) in FP8_WEIGHT_DTYPES
            for key, value in self.state_dict.items()
        ):
            blockers.append("plain FP8")
        return tuple(blockers)

    @classmethod
    def recover(
        cls,
        sd: dict[str, Any],
        *,
        what: str,
        header_layers: Mapping[str, Any],
        int8_in_header: bool,
        int8: bool,
        accept_int4: bool,
        nvfp4: bool,
        scaled_fp8: bool,
        consumed_by: torch.nn.Module | None = None,
        convert: KeyConversion | None = None,
        drop_stray_fp8_sidecars: bool = False,
        reserve: HostMemoryReserver | None = None,
    ) -> "SingleFileCheckpoint":
        """Take every side channel out of ``sd`` in the order the helpers require.

        ``what`` names the architecture in refusals and warnings. ``header_layers`` are the safetensors header's
        per-layer entries in ``sd``'s key space as passed (``{}`` without a header): they name nvfp4 layers and supply
        precision hints. ``int8_in_header`` permits int8/int4 formats declared only in the header and
        enables the unmarked-int8 diagnostic. An INT8 safety hint in the header always applies.

        The format capabilities: ``int8`` says whether the family decodes ComfyUI ``int8_tensorwise``. Without it,
        int8 markers stay in the dict and int8 weights in scope are refused. ``accept_int4`` adds the packed int4
        layouts and needs ``int8``. ``nvfp4`` says whether the family decodes nvfp4. ``scaled_fp8`` enables scaled-fp8
        recovery, which drops stray scales without a matching float8 weight. A family without scaled-fp8 support
        can set ``drop_stray_fp8_sidecars`` to remove leftover scale and marker keys after checking that no float8
        tensors are present. Otherwise unhandled scales and markers are refused.

        ``consumed_by`` narrows the unsupported-nvfp4 and unmarked-int8 refusals to weights that model consumes.
        ``convert`` runs after the nvfp4 pop. Refusals scoped to the model use its converted key space.
        """
        if accept_int4 and not int8:
            raise ValueError(f"{what}: packed int4 layers install through the int8 path, so accept_int4 needs int8.")
        if nvfp4 and convert is not None and convert.payloads is None:
            raise ValueError(f"{what}: a family that decodes nvfp4 must say how its conversion re-keys the payloads.")
        if nvfp4:
            nvfp4_payloads = pop_nvfp4_layers(sd, header_layers=header_layers)
        else:
            nvfp4_payloads = {}
            if consumed_by is None:
                reject_unsupported_nvfp4_layers(sd, header_layers, what)
        if convert is not None:
            _replace_contents(sd, convert.state_dict(sd))
            header_layers = convert.layers(header_layers)
            if nvfp4_payloads and convert.payloads is not None:
                nvfp4_payloads = convert.payloads(nvfp4_payloads)

        if not nvfp4 and consumed_by is not None:
            reject_unsupported_nvfp4_layers(sd, header_layers, what, consumed_by=consumed_by)

        int8_layers = (
            extract_int8_convrot_markers(
                sd, accept_int4=accept_int4, header_layers=header_layers, allow_header_only=int8_in_header
            )
            if int8
            else {}
        )
        reject_unmarked_int8_weights(
            sd, int8_layers, what, consumed_by, header_layers=header_layers if int8_in_header else None
        )
        fp8_layers: dict[str, Fp8ScaledLayer] = {}
        generated_fp8 = frozenset(
            path
            for path, hints in header_layers.items()
            if isinstance(path, str)
            and isinstance(hints, Mapping)
            and hints.get(INVOKEAI_GENERATED_FP8_HINT) is True
            and f"{path}.weight" in sd
        )
        fp8_plain_hints: dict[str, bool] = {}
        if int8_layers:
            layer_hints = _merge_fp8_layer_hints(sd, header_layers)
            scaled_paths = {
                weight_key.removesuffix(".weight")
                for weight_key, _scale_key in iter_weight_scale_pairs(sd)
                if getattr(sd.get(weight_key), "dtype", None) in FP8_WEIGHT_DTYPES
            }
            for key, weight in sd.items():
                if (
                    not isinstance(key, str)
                    or not key.endswith(".weight")
                    or getattr(weight, "dtype", None) is not FP8_DTYPE
                ):
                    continue
                path = key[: -len(".weight")]
                hints = layer_hints.get(path, {})
                if path not in scaled_paths and isinstance(hints, Mapping) and "full_precision_matrix_mult" in hints:
                    fp8_plain_hints[path] = bool(hints["full_precision_matrix_mult"])
            _replace_contents(sd, drop_unconsumed_quantization_sidecars(sd))
        elif scaled_fp8:
            layer_hints = _merge_fp8_layer_hints(sd, header_layers)
            admit_fp8_scale_extraction(sd, layer_hints, reserve)
            fp8_layers = extract_fp8_scaled_layers(sd, layer_hints=layer_hints)
        elif drop_stray_fp8_sidecars and not any(
            getattr(value, "dtype", None) in FP8_WEIGHT_DTYPES for value in sd.values()
        ):
            for key in list(sd):
                if is_scale_metadata_key(key):
                    del sd[key]
        else:
            # Not in the int8 scheme, whose layers carry `.weight_scale` too.
            reject_quantized_side_channel(sd, f"{what} checkpoint")

        checkpoint = cls.__new__(cls)
        checkpoint.state_dict = sd
        checkpoint.nvfp4_payloads = nvfp4_payloads
        checkpoint._int8_layers = int8_layers
        checkpoint._fp8_layers = fp8_layers
        checkpoint._fp8_plain_hints = fp8_plain_hints
        checkpoint._generated_fp8 = generated_fp8
        checkpoint._what = what
        checkpoint._installed = False
        return checkpoint

    def install(
        self,
        model: torch.nn.Module,
        dtype: torch.dtype,
        *,
        keep_fp8: bool,
        reserve: HostMemoryReserver,
        load: Callable[[dict[str, Any]], None],
        logger: Logger,
        skip_patterns: Iterable[str],
        source_tensors_mapped: bool | Collection[int] = False,
        dense: bool = False,
        generated_fp8: frozenset[str] = frozenset(),
    ) -> InstalledCheckpoint:
        """Reserve, fold or keep, cast, install and load ``state_dict`` into ``model``; attach the kept scales.

        One reservation before folding or widening weights covers the final dict, nvfp4 layers and recovered scales.
        Recovery can reserve separately before normalizing scales or widening MXFP8 grids. ``load`` is the family's
        state-dict load and completeness policy. It runs before the scales are attached. ``dense`` forces every
        recovered published quantized weight through its decoder once, including layers that would normally stay
        packed and paths protected by ``skip_patterns``. The dict is cleared once loaded. Installation takes
        ownership of the side channels and empties their views in place so those views cannot pin scale tensors
        during folding. Single use.
        """
        if self._installed:
            raise RuntimeError(f"{self._what}: this checkpoint has already been installed.")
        self._installed = True
        newly_generated_fp8 = generated_fp8
        generated_fp8 = generated_fp8 | self._generated_fp8
        sd = self.state_dict
        fp8_source_keys = (
            {
                key
                for key, value in sd.items()
                if isinstance(key, str)
                and key.endswith(".weight")
                and getattr(value, "dtype", None) in FP8_WEIGHT_DTYPES
            }
            if dense
            else set()
        )
        # Emptied in place, not rebound: a view a family took before this call must not pin the scale grids either.
        int8_layers, fp8_layers, payloads = dict(self._int8_layers), dict(self._fp8_layers), dict(self.nvfp4_payloads)
        for channel in (self._int8_layers, self._fp8_layers, self.nvfp4_payloads):
            channel.clear()
        patterns = tuple(skip_patterns)
        fp8_aliases = _fp8_dense_aliases(
            sd,
            (key[: -len(".weight")] for key in sd if key in fp8_source_keys),
            fp8_layers,
            self._what,
        )
        if generated_fp8:
            if int8_layers:
                raise ValueError(f"{self._what}: generated FP8 weights cannot be mixed with INT8/INT4 layers.")
            for path in sorted(generated_fp8):
                weight = sd.get(f"{path}.weight")
                layer = fp8_layers.get(path)
                if weight is None or weight.dtype is not torch.float8_e4m3fn or layer is None:
                    raise ValueError(
                        f"{self._what} generated FP8 layer '{path}' must have a scaled E4M3FN weight and scale."
                    )
                scale = layer.weight_scale
                if (
                    scale.dtype is not torch.float32
                    or scale.numel() != 1
                    or not torch.isfinite(scale).all()
                    or scale.item() <= 0
                    or layer.input_scale is not None
                ):
                    raise ValueError(
                        f"{self._what} generated FP8 layer '{path}' requires a positive finite FP32 scalar "
                        "weight_scale and no input_scale."
                    )
                if (
                    keep_fp8
                    and not dense
                    and not survives_split_and_cast(f"{path}.weight", weight, model, patterns, layer)
                ):
                    raise ValueError(
                        f"{self._what} generated FP8 layer '{path}' cannot be retained as scaled FP8 because it is "
                        "missing, protected, or has an unsupported weight shape or scale layout."
                    )
            if newly_generated_fp8 and (dense or not keep_fp8):
                raise ValueError(
                    f"{self._what} newly generated FP8 weights must remain scaled FP8 during this load. "
                    "Choose Dense storage or an FP8-capable device before producing them."
                )
        if dense and payloads:
            validate_dense_nvfp4_layers(model, sd, payloads, patterns, architecture=self._what)

        kept_int8: dict[str, dict[str, Any]] = {}
        kept_fp8 = 0
        fp8_validation_bytes = max(
            (finite_check_scratch_bytes(sd[key].shape) for key in fp8_source_keys if key in sd), default=0
        )
        if int8_layers:
            kept_int8 = install_int8_convrot_layers(
                model,
                sd,
                int8_layers,
                dtype,
                architecture=self._what,
                reserve=reserve,
                skip_patterns=patterns,
                extra_reserved_bytes=predict_nvfp4_install_size(model, payloads, dtype, patterns, dense=dense),
                extra_host_bytes=(
                    predict_nvfp4_install_host_size(model, payloads, dtype, patterns, dense=dense)
                    + fp8_validation_bytes
                ),
                source_tensors_mapped=source_tensors_mapped,
                dense=dense,
                keep_fp8=keep_fp8 and not dense,
            )
            kept_fp8 = sum(
                1
                for key, value in sd.items()
                if isinstance(key, str)
                and key.endswith(".weight")
                and getattr(value, "dtype", None) in FP8_WEIGHT_DTYPES
            )
        else:
            reserve_for_load(
                reserve,
                sd,
                dtype,
                keep_fp8=keep_fp8 and not dense,
                model=model,
                fp8_layers=fp8_layers,
                nvfp4_payloads=payloads,
                skip_patterns=patterns,
                source_tensors_mapped=source_tensors_mapped,
                extra_host_bytes=fp8_validation_bytes,
                dense=dense,
            )
            if dense:
                _fold_fp8_layers_in_order(sd, fp8_layers, dtype, generated_fp8, aliases=fp8_aliases)
                fp8_layers = {}
            elif fp8_layers and not keep_fp8:
                _fold_fp8_layers_in_order(sd, fp8_layers, dtype, generated_fp8)
                fp8_layers = {}
            fp8_layers = split_fp8_scaled_layers(sd, fp8_layers, dtype, model=model, skip_patterns=patterns)
            if keep_fp8 and not dense and (missing_generated := generated_fp8.difference(fp8_layers)):
                raise ValueError(
                    f"{self._what} generated FP8 layer(s) were not retained: {', '.join(sorted(missing_generated))}."
                )
            if dense:
                cast_dense_aliases(sd, dtype, fp8_aliases)
            else:
                kept_fp8 = cast_state_dict(sd, dtype, keep_fp8=keep_fp8, model=model, skip_patterns=patterns)

        packed = (
            install_nvfp4_layers(model, sd, payloads, dtype, patterns, dense=dense, architecture=self._what)
            if payloads
            else 0
        )
        if dense:
            for key in fp8_source_keys:
                require_finite_dense_weight(
                    sd.get(key), architecture=self._what, path=key[: -len(".weight")], source="fp8", dtype=dtype
                )
        load(sd)
        if self._fp8_plain_hints:
            respect_hints = full_precision_hints_respected()
            for path, full_precision_matmul in self._fp8_plain_hints.items():
                try:
                    module = model.get_submodule(path)
                except AttributeError:
                    continue
                weight = getattr(module, "weight", None)
                if isinstance(weight, torch.Tensor) and weight.dtype is FP8_DTYPE:
                    module._fp8_full_precision_matmul = full_precision_matmul and respect_hints
        self._fp8_plain_hints.clear()
        # `assign=True` aliases every parameter to its entry here; an FP8 Storage cast that follows must not find
        # both widths reachable.
        sd.clear()

        attached = 0
        if fp8_layers:
            attached = attach_fp8_scales(model, fp8_layers)
            for path in generated_fp8:
                module = model.get_submodule(path)
                scale = getattr(module, "weight_scale", None)
                if scale is None or scale.dtype is not torch.float32 or scale.numel() != 1:
                    raise ValueError(
                        f"{self._what} generated FP8 layer '{path}' did not receive its FP32 scalar scale."
                    )
                if getattr(module, "input_scale", None) is not None:
                    raise ValueError(f"{self._what} generated FP8 layer '{path}' unexpectedly received an input_scale.")
                module._fp8_generated = True
            warn_on_unattached_scales(logger, self._what, attached, fp8_layers)
        return InstalledCheckpoint(
            int8_layers=kept_int8,
            int8_marked=len(int8_layers),
            fp8_layers=fp8_layers,
            fp8_attached=attached,
            fp8_kept=kept_fp8,
            nvfp4_packed=packed,
            nvfp4_marked=len(payloads),
        )
