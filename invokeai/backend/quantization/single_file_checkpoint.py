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

from invokeai.backend.quantization.fp8_scaled import (
    FP8_WEIGHT_DTYPES,
    Fp8ScaledLayer,
    admit_fp8_scale_extraction,
    attach_fp8_scales,
    cast_state_dict,
    dequantize_fp8_scaled,
    extract_comfy_quant_hints,
    extract_fp8_scaled_layers,
    is_scale_metadata_key,
    reject_quantized_side_channel,
    split_fp8_scaled_layers,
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
        fp8 hints, winning over per-layer ``.comfy_quant`` hints. ``int8_in_header`` makes header entries available to
        the int8/int4 decoder and the unmarked-int8 diagnostic, even when int8 decoding is disabled.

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

        int8_header = header_layers if int8_in_header else None
        int8_layers = (
            extract_int8_convrot_markers(sd, accept_int4=accept_int4, header_layers=int8_header) if int8 else {}
        )
        reject_unmarked_int8_weights(sd, int8_layers, what, consumed_by, header_layers=int8_header)
        fp8_layers: dict[str, Fp8ScaledLayer] = {}
        if int8_layers:
            _replace_contents(sd, drop_unconsumed_quantization_sidecars(sd))
        elif scaled_fp8:
            layer_hints = {**extract_comfy_quant_hints(sd), **header_layers}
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
    ) -> InstalledCheckpoint:
        """Reserve, fold or keep, cast, install and load ``state_dict`` into ``model``; attach the kept scales.

        One reservation before folding or widening weights covers the final dict, nvfp4 layers and recovered scales.
        Recovery can reserve separately before normalizing scales or widening MXFP8 grids. ``load`` is the family's
        state-dict load and completeness policy. It runs before the scales are attached. The dict is cleared once
        loaded. Installation takes ownership of the side channels and empties their views in place so those views
        cannot pin scale tensors during folding. Single use.
        """
        if self._installed:
            raise RuntimeError(f"{self._what}: this checkpoint has already been installed.")
        self._installed = True
        sd = self.state_dict
        # Emptied in place, not rebound: a view a family took before this call must not pin the scale grids either.
        int8_layers, fp8_layers, payloads = dict(self._int8_layers), dict(self._fp8_layers), dict(self.nvfp4_payloads)
        for channel in (self._int8_layers, self._fp8_layers, self.nvfp4_payloads):
            channel.clear()
        patterns = tuple(skip_patterns)

        kept_int8: dict[str, dict[str, Any]] = {}
        kept_fp8 = 0
        if int8_layers:
            kept_int8 = install_int8_convrot_layers(
                model,
                sd,
                int8_layers,
                dtype,
                architecture=self._what,
                reserve=reserve,
                skip_patterns=patterns,
                extra_reserved_bytes=predict_nvfp4_install_size(model, payloads, dtype, patterns),
                extra_host_bytes=predict_nvfp4_install_host_size(model, payloads, dtype, patterns),
                source_tensors_mapped=source_tensors_mapped,
            )
        else:
            reserve_for_load(
                reserve,
                sd,
                dtype,
                keep_fp8=keep_fp8,
                model=model,
                fp8_layers=fp8_layers,
                nvfp4_payloads=payloads,
                skip_patterns=patterns,
                source_tensors_mapped=source_tensors_mapped,
            )
            if fp8_layers and not keep_fp8:
                dequantize_fp8_scaled(sd, fp8_layers, dtype)
                fp8_layers = {}
            fp8_layers = split_fp8_scaled_layers(sd, fp8_layers, dtype, model=model, skip_patterns=patterns)
            kept_fp8 = cast_state_dict(sd, dtype, keep_fp8=keep_fp8, model=model, skip_patterns=patterns)

        packed = install_nvfp4_layers(model, sd, payloads, dtype, patterns) if payloads else 0
        load(sd)
        # `assign=True` aliases every parameter to its entry here; an FP8 Storage cast that follows must not find
        # both widths reachable.
        sd.clear()

        attached = 0
        if fp8_layers:
            attached = attach_fp8_scales(model, fp8_layers)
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
