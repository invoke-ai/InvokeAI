"""The prologue every text encoder node shares: reserve, lock, patch, and undo.

A node keeps what belongs to its family (tokenizing, templates, layer choice, output), and runs its forward inside
`text_encoder_on_device`. Tokenizers and processors need no lock, since they have no device residency: use their
handle's `.model`. Keep that handle, like the encoder's, in a local for as long as its model is in use: its first-use
claim is what keeps a record nobody has locked yet in the RAM cache while later loads make room (issue #7513).
"""

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Generic, TypeVar

import torch

from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.patches.layer_patcher import LayerPatcher, PatchSpec
from invokeai.backend.quantization.dequantizing_linear import requires_sidecar_patching
from invokeai.backend.util.fp8 import get_model_compute_dtype
from invokeai.backend.working_memory.sidecar_residual import transient_bytes

L = TypeVar("L")
"""The caller's own record of a LoRA, handed back for those that patched something."""


@dataclass(frozen=True)
class EncoderLoras(Generic[L]):
    """The LoRAs to patch into an encoder while it is locked.

    `entries` pairs each patch spec with the caller's record of it. It is consumed once, and only after the encoder is
    locked, so a lazy iterable loads its LoRAs then. `dtype` is the dtype of sidecar patch weights, for a node whose
    choice is not the dtype the model computes in (`None`).
    """

    entries: Iterable[tuple[L, PatchSpec]]
    key_prefix: str
    suppress_warning_layers: re.Pattern | None = None
    dtype: torch.dtype | None = None


class LoraRecorder(Generic[L]):
    """Splits `entries` into what `LayerPatcher` takes and collects the records of the specs that applied."""

    def __init__(self, entries: Iterable[tuple[L, PatchSpec]]):
        self._entries = entries
        self._records: list[L] = []
        self.applied: list[L] = []

    def patches(self) -> Iterator[PatchSpec]:
        for record, spec in self._entries:
            self._records.append(record)
            yield spec

    def on_patch_applied(self, index: int) -> None:
        self.applied.append(self._records[index])


@dataclass(frozen=True)
class LockedTextEncoder(Generic[L]):
    model: torch.nn.Module
    device: torch.device
    """The device to put inputs on: the encoder's compute device, wherever partial loading left its weights."""
    working_mem_bytes: int
    """What the lock reserved, for a second model that has to fit beside the same forward."""
    applied_loras: list[L]
    """The records of the LoRAs that patched at least one layer, in order."""


@contextmanager
def text_encoder_on_device(
    encoder_info: LoadedModel,
    *,
    activation_bytes: int = 0,
    loras: EncoderLoras[L] | None = None,
) -> Iterator[LockedTextEncoder[L]]:
    """Lock a text encoder on its compute device, patched with `loras`, with room for one forward.

    The reservation covers what the model itself allocates per forward (dequantization, fp8 casts) plus
    `activation_bytes`, the caller's estimate for anything else. Patches are undone before the lock is released.
    """
    model = encoder_info.model
    device = encoder_info.compute_device
    working_mem_bytes = transient_bytes(model, get_model_compute_dtype(model)) + activation_bytes
    # The cache reads 0 as no reservation of the caller's own and keeps its default working memory.
    with encoder_info.model_on_device(working_mem_bytes=working_mem_bytes) as (cached_weights, encoder):
        if loras is None:
            yield LockedTextEncoder(encoder, device, working_mem_bytes, [])
            return
        recorder = LoraRecorder(loras.entries)
        with LayerPatcher.apply_smart_model_patches(
            model=encoder,
            patches=recorder.patches(),
            prefix=loras.key_prefix,
            dtype=loras.dtype or get_model_compute_dtype(encoder),
            cached_weights=cached_weights,
            # The patcher does not detect quantized layers itself, and they cannot take a direct patch.
            force_sidecar_patching=requires_sidecar_patching(encoder, encoder_info.config.format),
            suppress_warning_layers=loras.suppress_warning_layers,
            # Only matters on integrated CUDA, where patch allocations share the pool model moves fill.
            admission_device=device,
            on_patch_applied=recorder.on_patch_applied,
        ):
            yield LockedTextEncoder(encoder, device, working_mem_bytes, recorder.applied)
