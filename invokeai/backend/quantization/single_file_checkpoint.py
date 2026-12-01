"""The quantized single-file load sequence, owned in one place.

A single-file checkpoint reaches a family loader as one state dict carrying up to three side channels: int8/int4
convrot markers, scaled-fp8 scales and nvfp4 packed payloads. Taking it into a module is a sequence whose order is
the contract, and each step's reason lives in the helper it calls:

``SingleFileCheckpoint.recover`` -- before the family reads anything it builds the model from off the dict: pop nvfp4
payloads, convert keys to the model's, read int8 markers, refuse unmarked int8 weights, decide the scheme, recover fp8
scales. Each format is a capability the family declares; a format it does not decode is refused here, before anything
is reserved.

``SingleFileCheckpoint.install`` -- once the model is built: reserve RAM for everything the load will hold, fold or
keep, cast, install packed layers, load, drop the dict's references, attach scales.

The family keeps what is its own: reading the file, its key conversion (a ``KeyConversion`` that carries the side
channel), building the model, its ``load_state_dict`` policy and its log lines. ``reserve`` and ``load`` are callables
so this package keeps no import edge into the model cache.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from logging import Logger
from types import MappingProxyType
from typing import Any

import torch

from invokeai.backend.quantization.fp8_scaled import (
    Fp8ScaledLayer,
    attach_fp8_scales,
    cast_state_dict,
    dequantize_fp8_scaled,
    extract_comfy_quant_hints,
    extract_fp8_scaled_layers,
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
    predict_nvfp4_install_size,
)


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
    ) -> "SingleFileCheckpoint":
        """Take every side channel out of ``sd`` in the order the helpers require.

        ``what`` names the architecture in refusals and warnings. ``header_layers`` are the safetensors header's
        per-layer entries in ``sd``'s key space as passed (``{}`` without a header): they name nvfp4 layers and supply
        fp8 hints, winning over per-layer ``.comfy_quant`` hints. ``int8_in_header`` says whether they may also name
        int8/int4 layers; without it the unmarked-int8 refusal says the header was not read.

        The format capabilities: ``int8`` says whether the family decodes ComfyUI ``int8_tensorwise`` at all; without
        it no marker is read (a stray one stays in the dict for the fp8 hint reader or the side-channel refusal) and
        every int8 weight is refused. ``accept_int4`` adds the packed int4 layouts and needs ``int8``. ``nvfp4`` says
        whether the family decodes nvfp4. ``scaled_fp8`` says whether it decodes ComfyUI scaled fp8; with it, a scale
        beside a weight that is not float8 is dropped rather than applied, and without it a file that is not int8 and
        still carries scales or markers is refused.

        ``consumed_by`` narrows the unmarked-int8 refusal to weights that model consumes. ``convert`` runs right after
        the nvfp4 pop; everything after it reads the model's key space.
        """
        if accept_int4 and not int8:
            raise ValueError(f"{what}: packed int4 layers install through the int8 path, so accept_int4 needs int8.")
        if nvfp4 and convert is not None and convert.payloads is None:
            raise ValueError(f"{what}: a family that decodes nvfp4 must say how its conversion re-keys the payloads.")
        nvfp4_payloads = pop_nvfp4_layers(sd, header_layers=header_layers) if nvfp4 else {}
        if convert is not None:
            _replace_contents(sd, convert.state_dict(sd))
            header_layers = convert.layers(header_layers)
            if nvfp4_payloads and convert.payloads is not None:
                nvfp4_payloads = convert.payloads(nvfp4_payloads)

        int8_header = header_layers if int8_in_header else None
        int8_layers = (
            extract_int8_convrot_markers(sd, accept_int4=accept_int4, header_layers=int8_header) if int8 else {}
        )
        reject_unmarked_int8_weights(sd, int8_layers, what, consumed_by, header_layers=int8_header)
        fp8_layers: dict[str, Fp8ScaledLayer] = {}
        if int8_layers:
            _replace_contents(sd, drop_unconsumed_quantization_sidecars(sd))
        elif scaled_fp8:
            fp8_layers = extract_fp8_scaled_layers(sd, layer_hints={**extract_comfy_quant_hints(sd), **header_layers})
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
        reserve: Callable[[int], None],
        load: Callable[[dict[str, Any]], None],
        logger: Logger,
        skip_patterns: Iterable[str],
    ) -> InstalledCheckpoint:
        """Reserve, fold or keep, cast, install and load ``state_dict`` into ``model``; attach the kept scales.

        One reservation, made before anything in the dict is widened, covers the dict as it will be held, the nvfp4
        layers and the recovered scales. ``load`` is the family's ``load_state_dict`` and completeness policy; it runs
        after every cast and before the scales are attached. The dict is cleared once loaded. This object gives up its
        side channels before any of it runs, so it holds no tensors while the fold runs or afterwards. Single use.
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
