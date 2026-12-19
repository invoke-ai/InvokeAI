"""The per-forward cost of patches that ride beside a layer's weight instead of changing it, shared by the transformer
denoise estimators (`krea2`, `qwen_image`).

A patch that is no `LoRALayer` (LoKr, LoHa, DoRA, a full layer) costs a full residual weight per forward on a layer that
is patched as a sidecar: a quantized or fp8-stored layer, or one partial loading leaves in RAM. Derived from the code
path (`autocast_linear_forward_sidecar_patches` hands them to `_aggregate_patch_parameters`, which per forward copies
the base weight to the device and dequantizes it again, and builds the full residual weight, cast to the input's dtype,
beside the base output), not measured.
"""

import math
from collections.abc import Callable, Sequence
from typing import Final

import torch

from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.dora_layer import DoRALayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.sidecar_working_memory import sidecar_module_update_bytes
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear, peak_dequant_transient_bytes
from invokeai.backend.util.calc_tensor_size import module_bytes
from invokeai.backend.util.fp8 import peak_fp8_cast_transient_bytes

_RESIDUAL_BYTES_PER_ELEMENT: Final = torch.float32.itemsize
"""A sidecar residual weight is built in at most float32, then cast to the input's dtype."""


def transient_bytes(module: torch.nn.Module, dtype: torch.dtype) -> int:
    """The dequantization and fp8 cast transients of one leaf layer's forward."""
    return peak_dequant_transient_bytes(module, dtype, include_streamed_weights=False) + peak_fp8_cast_transient_bytes(
        module, dtype
    )


def sidecar_residual_bytes(
    transformer: torch.nn.Module,
    patches: Sequence[ModelPatchRaw],
    prefix: str,
    dtype: torch.dtype,
    weights_resident: bool,
    *,
    rows_for_path: Callable[[str], int | None] | None = None,
) -> int:
    """The largest per-forward residual a patch that is no `LoRALayer` costs on a layer patched as a sidecar; 0 without
    such a patch. For the largest layer such a patch targets: the layer's streamed copy (unless resident), its
    dequantization or fp8 cast transient, and its weight's elements at float32 plus the compute dtype. Once, since the
    layers run one after another. A packed nvfp4 weight counts half its logical elements, so the residual reads low
    there; its dequantization transient covers that gap for fp32 compute and, at bf16/fp16 compute, for layers up to
    about 1024 rows — wider nvfp4 sidecar layers are not covered yet (the seam is measured at the DoRA working-memory
    milestone). Layer keys start with `prefix` and are resolved as
    `LayerPatcher` resolves them. A caller can supply row counts for selected DoRA linears. On those modules,
    the dense sidecar workspace includes one sidecar output and uses the logical weight dimensions.
    """
    targets: dict[torch.nn.Module, tuple[str, list[BaseLayerPatch]]] = {}
    for patch in patches:
        flattened = not any("." in key for key in patch.layers)
        for key, layer in patch.layers.items():
            if isinstance(layer, LoRALayer) or not key.startswith(prefix):
                continue
            try:
                path, module = LayerPatcher._get_submodule(
                    transformer, key[len(prefix) :], layer_key_is_flattened=flattened
                )
            except AttributeError:
                continue
            targets.setdefault(module, (path, []))[1].append(layer)

    peak = 0
    for module, (path, layers) in targets.items():
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            continue
        # Weight-reading patches decode again after the base forward has released its native workspace.
        transient = (
            module.dequant_transient_bytes(dtype)
            if isinstance(module, DequantizingLinear)
            else transient_bytes(module, dtype)
        )
        if weights_resident and not transient:
            # A resident dense layer is patched directly: its weight changes once, not per forward.
            continue
        streamed = 0 if weights_resident else module_bytes(module)
        residual = transient + math.prod(weight.shape) * (_RESIDUAL_BYTES_PER_ELEMENT + dtype.itemsize)
        rows = rows_for_path(path) if rows_for_path is not None else None
        if (
            rows is not None
            and isinstance(module, (torch.nn.Linear, DequantizingLinear))
            and any(isinstance(layer, DoRALayer) for layer in layers)
        ):
            # A model-specific patch such as Krea-2's bias-only diff_b can still form a zero weight residual.
            residual = sidecar_module_update_bytes(
                module, layers, rows=rows, dtype=dtype, unsupported_workspace=(residual, dtype.itemsize)
            )
        peak = max(peak, streamed + residual)
    return peak
