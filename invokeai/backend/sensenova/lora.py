"""Temporary native SenseNova generation-expert LoRA patches."""

import copy
import math
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager

import torch
from torch import nn

from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.patches.layer_patcher import LayerPatcher, PatchSpec
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.lora_conversions.sensenova_lora_conversion_utils import (
    SENSENOVA_LORA_TRANSFORMER_PREFIX,
)
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw


@contextmanager
def apply_sensenova_loras(
    model: nn.Module,
    adapters: Iterable[tuple[LoadedModel, float]],
    *,
    device: torch.device,
    cached_weights: dict[str, torch.Tensor] | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> Iterator[None]:
    """Patch a device-locked unified model or generation expert temporarily.

    The caller owns the model's generation and device-residency scopes.
    Adapter cache pins remain active until patch restoration completes.
    """
    with ExitStack() as stack:
        patches: list[PatchSpec] = []

        for handle, strength in adapters:
            if check_cancel is not None:
                check_cancel()

            if not math.isfinite(strength):
                raise ValueError("SenseNova LoRA strength must be finite.")

            if strength == 0:
                continue

            adapter = stack.enter_context(handle.model_in_ram())

            if not isinstance(adapter, ModelPatchRaw):
                raise ValueError("Expected a SenseNova LoRA model.")

            layers = {}

            for name, layer in adapter.layers.items():
                if not name.startswith(SENSENOVA_LORA_TRANSFORMER_PREFIX):
                    raise ValueError(f"Unsupported SenseNova LoRA key: {name}")

                target = name.removeprefix(SENSENOVA_LORA_TRANSFORMER_PREFIX)

                if "_mot_gen" not in target or not isinstance(layer, LoRALayer):
                    raise ValueError(f"Unsupported SenseNova LoRA layer: {name}")

                try:
                    module = model.get_submodule(target)
                except AttributeError as exc:
                    raise ValueError(f"Missing SenseNova LoRA target: {target}") from exc

                if not isinstance(module, nn.Linear):
                    raise ValueError(f"Expected a linear SenseNova LoRA target: {target}")

                expected = (layer.up.shape[0], layer.down.shape[1])

                if tuple(module.weight.shape) != expected:
                    raise ValueError(f"Incompatible SenseNova LoRA target shape: {target}")

                # LayerPatcher may temporarily rebind tensor attributes.
                # Never mutate the cache-owned adapter layer objects.
                layers[name] = copy.copy(layer)

            if not layers:
                raise ValueError("SenseNova LoRA has no supported targets.")

            patches.append((ModelPatchRaw(layers), strength))

        if check_cancel is not None:
            check_cancel()

        if patches:
            stack.enter_context(
                LayerPatcher.apply_smart_model_patches(
                    model=model,
                    patches=patches,
                    prefix=SENSENOVA_LORA_TRANSFORMER_PREFIX,
                    dtype=torch.bfloat16,
                    cached_weights=cached_weights,
                    admission_device=device,
                )
            )

        if check_cancel is not None:
            check_cancel()

        yield
