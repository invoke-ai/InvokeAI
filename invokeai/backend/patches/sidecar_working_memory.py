"""The room a transformer's LoRAs need while it samples, beside its activations."""

from collections.abc import Iterable, Mapping, Sequence

import torch

from invokeai.backend.model_manager.taxonomy import ModelFormat
from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.dora_layer import DoRALayer
from invokeai.backend.patches.layers.full_layer import FullLayer
from invokeai.backend.patches.layers.loha_layer import LoHALayer
from invokeai.backend.patches.layers.lokr_layer import LoKRLayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.layers.merged_layer_patch import MergedLayerPatch
from invokeai.backend.patches.layers.swapped_halves_layer_patch import SwappedHalvesLayerPatch
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.dequantizing_linear import requires_sidecar_patching
from invokeai.backend.quantization.fp8_scaled import count_fp8_weights

# `out_features x in_features` tensors a sidecar holds at once while it turns a layer of each kind into a weight
# update (`autocast_linear_forward_sidecar_patches`): the weight cast or dequantized to the compute dtype, plus the
# layer's own. A full layer scales its diff into a new tensor; LoKR builds kron(w1, w2), then scales it; LoHA holds
# its two products and theirs. DoRA holds its scaled delta, the updated weight and their difference, 4 in all; the
# input-dim (LyCORIS) magnitude's column norm, over a transposed view, measured another third of a copy on CUDA
# (gate_layer, bf16), so DoRA is priced at 5 before accounting for FP32 promotion. A low-rank layer
# forms none: it adds its output only.
_SIDECAR_WEIGHT_COPIES: dict[type[BaseLayerPatch], int] = {
    FullLayer: 2,
    LoKRLayer: 3,
    LoHALayer: 4,
    DoRALayer: 5,
}
# The same for a layer in a `SwappedHalvesLayerPatch`, which swaps the weight its layer reads and the update it
# returns, one copy each, and takes no low-rank shortcut: the update of every kind is formed. Measured on the CPU with
# an fp8 weight: 4 copies for a low-rank, full or LoKR layer and 5 for LoHA and DoRA; DoRA is priced one higher for
# the column norm CUDA adds, as above.
_SWAPPED_SIDECAR_WEIGHT_COPIES: dict[type[BaseLayerPatch], int] = {
    LoRALayer: 4,
    FullLayer: 4,
    LoKRLayer: 4,
    LoHALayer: 5,
    DoRALayer: 6,
}


def _elements(layer: BaseLayerPatch) -> int:
    """Elements of a patch layer's tensors, which a sidecar holds in the compute dtype whatever it was loaded in."""
    if isinstance(layer, SwappedHalvesLayerPatch):
        layer = layer.layer
    if isinstance(layer, MergedLayerPatch):
        return sum(_elements(sub_layer) for sub_layer in layer.lora_layers)
    return sum(value.numel() for value in vars(layer).values() if isinstance(value, torch.Tensor))


def _weight_copies(layer: BaseLayerPatch) -> int:
    if isinstance(layer, SwappedHalvesLayerPatch):
        return _SWAPPED_SIDECAR_WEIGHT_COPIES[type(layer.layer)]
    if isinstance(layer, MergedLayerPatch):
        # The merge adds each sub-layer's update to a zero tensor of the whole weight, beside the largest sub-layer's
        # own tensors; only MOSS-Image's LoKr on a fused qkv makes one, of LoKR pieces. Measured on the CPU with an
        # fp8 weight, in copies of the weight, for two to four row ranges: a merge of LoKR pieces peaks at 2.5-3.5,
        # the lower for more, smaller ranges. One copy for the merge plus a piece's 3 is a copy over the highest
        # measure and over-reserves by up to two copies where the rows are cut small.
        return 1 + max(_weight_copies(sub_layer) for sub_layer in layer.lora_layers)
    return _SIDECAR_WEIGHT_COPIES[type(layer)]


def _weight_workspace_bytes(layer: BaseLayerPatch, weight_elements: int, dtype: torch.dtype) -> tuple[int, int]:
    """Dense update workspace in bytes and the residual's bytes per element."""
    copies = _weight_copies(layer)
    wrapped = isinstance(layer, SwappedHalvesLayerPatch)
    leaf = layer.layer if wrapped else layer
    if not isinstance(leaf, DoRALayer) or dtype not in (torch.bfloat16, torch.float16):
        return copies * weight_elements * dtype.itemsize, dtype.itemsize

    # The sidecar's original base and any swapped input are still in the inference dtype.
    # DoRA widens the base, up and down, and computes the delta, direction, norm workspace
    # and residual in FP32. A subsequent layer may run while an FP32 residual is still live.
    base_copies = 1 + wrapped
    fp32 = torch.float32.itemsize
    matrix_bytes = weight_elements * (base_copies * dtype.itemsize + (copies - base_copies + 1) * fp32)
    factor_bytes = (leaf.up.numel() + leaf.down.numel()) * fp32
    return matrix_bytes + factor_bytes, fp32


def sidecar_module_update_bytes(
    module: torch.nn.Module,
    layers: Sequence[BaseLayerPatch],
    *,
    rows: int,
    dtype: torch.dtype,
    unsupported_workspace: tuple[int, int] | None = None,
) -> int:
    """Reserve one linear's update for its sidecar layers, excluding patch tensors and streamed weights.

    Dense updates use the module's logical input and output widths, including for packed weights. For each
    unsupported dense layer, use `unsupported_workspace` (workspace bytes, residual bytes per element) if supplied.
    That layer still counts toward the live residuals. By default an unsupported layer raises KeyError.
    """
    if not layers:
        return 0
    rank = 0
    weight_elements = 0
    dense = []
    for layer in layers:
        if isinstance(layer, LoRALayer):
            rank = max(rank, layer.down.shape[0])
        else:
            weight_elements = module.out_features * module.in_features
            try:
                workspace = _weight_workspace_bytes(layer, weight_elements, dtype)
            except KeyError:
                if unsupported_workspace is None:
                    raise
                workspace = unsupported_workspace
            dense.append(workspace)

    output_bytes = rows * module.out_features * dtype.itemsize
    update_bytes = output_bytes + rows * rank * dtype.itemsize
    if dense:
        residual_size = max(itemsize for _, itemsize in dense)
        residuals = min(len(dense) - 1, 2)
        aggregation_bytes = update_bytes + max(workspace for workspace, _ in dense)
        aggregation_bytes += residuals * weight_elements * residual_size
        # The final linear runs with the base and aggregate still live, plus a cast of the aggregate if needed.
        # Its result coexists with the base output until the in-place add.
        cast_size = dtype.itemsize if residual_size != dtype.itemsize else 0
        matmul_bytes = weight_elements * (dtype.itemsize + residual_size + cast_size) + 2 * output_bytes
        return max(aggregation_bytes, matmul_bytes)
    return update_bytes


def lora_sidecar_bytes(
    patches: Iterable[ModelPatchRaw],
    transformer: torch.nn.Module,
    model_format: ModelFormat,
    *,
    prefix: str,
    rows: int,
    per_sample_rows: Mapping[str, int],
    dtype: torch.dtype,
) -> int:
    """Room the LoRA `patches` need on `transformer` while it samples in `dtype`, beside the activations.

    A layer merged into the weights computes its update once, before the first step, in room the activations take
    only afterwards. A layer run as a sidecar holds its tensors in the compute dtype, and each forward of its module
    adds:

    - an update of the module's output, `rows` rows (those `per_sample_rows` names: its own count, for a Linear that
      reads the timestep embedding), with a low-rank layer's `rank` columns beside it;
    - for any layer but a low-rank one, the largest dense update workspace in bytes. For DoRA this includes
      the FP32 promotion of a half-precision base and factors. A running sum stays live from the second dense
      patch on the module, and the previous layer's residual can also stay live from the third.

    At high row counts the final dense residual matmul can peak higher: the base weight, aggregated residual
    and any cast of it coexist with both the base and residual outputs.

    Modules run one after another, so only the largest such update counts. On GGUF, int8 and fp8 weights every layer
    is a sidecar, kept on the device: all the sidecars' tensors are counted, plus that update. Other formats merge, but
    the patcher wraps any layer partial loading leaves on the CPU, and that sidecar copies its tensors to the device
    for each forward; which layers stay on the CPU is unknown before the transformer is locked, so one module's worth
    is reserved: the largest of its tensors plus its update. Only layers keyed `prefix` + module path are counted, and
    only on modules `transformer` has: the patcher skips the others.
    """
    patches = list(patches)
    if not patches:
        return 0
    modules = dict(transformer.named_modules())
    layers_by_path: dict[str, list[BaseLayerPatch]] = {}
    for patch in patches:
        for key, layer in patch.layers.items():
            if not key.startswith(prefix):
                continue
            path = key[len(prefix) :]
            if path not in modules:
                continue
            layers_by_path.setdefault(path, []).append(layer)
    elements: dict[str, int] = {}
    updates: dict[str, int] = {}
    for path, layers in layers_by_path.items():
        module = modules[path]
        elements[path] = sum(_elements(layer) for layer in layers)
        updates[path] = sidecar_module_update_bytes(module, layers, rows=per_sample_rows.get(path, rows), dtype=dtype)
    if requires_sidecar_patching(transformer, model_format) or count_fp8_weights(transformer):
        return sum(elements.values()) * dtype.itemsize + max(updates.values(), default=0)
    return max((elements[path] * dtype.itemsize + updates[path] for path in elements), default=0)
