"""The room a transformer's LoRAs need while it samples, beside its activations."""

from collections.abc import Iterable, Mapping, Sequence

import torch

from invokeai.backend.model_manager.taxonomy import ModelFormat
from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch, patch_tensors
from invokeai.backend.patches.layers.dora_layer import DoRALayer, FactorizedDoRALayer, WeightDecomposedLayer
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
# (gate_layer, bf16), so DoRA is priced at 5 before accounting for FP32 promotion. This is also the fallback for
# a wrapped or otherwise unpriced LoKr/LoHa with magnitude. A low-rank layer forms no weight, and the plain ones of a
# module, which run as one stack, not even a residual of the output's size (`sidecar_module_update_bytes`).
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
    return sum(tensor.numel() for _, _, tensor in patch_tensors(layer))


def _priced_type(layer: BaseLayerPatch) -> type[BaseLayerPatch]:
    """The type whose copy count prices `layer` on the general path."""
    return DoRALayer if isinstance(layer, WeightDecomposedLayer) else type(layer)


def _weight_copies(layer: BaseLayerPatch) -> int:
    if isinstance(layer, SwappedHalvesLayerPatch):
        return _SWAPPED_SIDECAR_WEIGHT_COPIES[_priced_type(layer.layer)]
    if isinstance(layer, MergedLayerPatch):
        # The merge adds each sub-layer's update to a zero tensor of the whole weight, beside the largest sub-layer's
        # own tensors; only MOSS-Image's LoKr on a fused qkv makes one, of LoKR pieces. Measured on the CPU with an
        # fp8 weight, in copies of the weight, for two to four row ranges: a merge of LoKR pieces peaks at 2.5-3.5,
        # the lower for more, smaller ranges. One copy for the merge plus a piece's 3 is a copy over the highest
        # measure and over-reserves by up to two copies where the rows are cut small.
        return 1 + max(_weight_copies(sub_layer) for sub_layer in layer.lora_layers)
    return _SIDECAR_WEIGHT_COPIES[_priced_type(layer)]


def _weight_workspace_bytes(
    layer: BaseLayerPatch, weight_elements: int, bias_elements: int, dtype: torch.dtype
) -> tuple[int, int]:
    """Dense update workspace in bytes and the residual's bytes per element."""
    if isinstance(layer, FactorizedDoRALayer) and isinstance(layer.layer, (LoKRLayer, LoHALayer)):
        factors = layer.layer
        bias = factors.bias
        matrices = [tensor for _, name, tensor in patch_tensors(factors) if name != "bias"]
        if all(tensor.ndim == 2 and tensor.layout == torch.strided for tensor in matrices) and (
            bias is None or bias.layout == torch.strided
        ):
            promoted = dtype in (torch.bfloat16, torch.float16)
            itemsize = torch.float32.itemsize if promoted else dtype.itemsize
            # DoKr scales the Kronecker product into a second matrix. Even if both operands are reconstructed,
            # their sizes multiply to the weight's size, so their sum is at most one matrix plus one element.
            # DoHa holds both factor products and their Hadamard product. Both use the update as the direction,
            # then hold two matrices to subtract the base and scale the residual.
            if isinstance(factors, LoKRLayer):
                update_elements = 2 * weight_elements + int(factors.w1 is None and factors.w2 is None)
            else:
                update_elements = 3 * weight_elements
            if not layer.magnitude_is_out_dim:
                # Preserve the existing allowance for accelerator column norm scratch.
                update_elements += weight_elements
            norm_elements = 3 * layer.dora_scale.numel()  # Norm, clamped norm and scale ratio.
            # The base bias may be cast. The aggregate and a preceding residual may hold biases, and the active
            # patch can hold its bias update beside its scaled result.
            residual_bias_elements = 2 * bias_elements + (2 * bias.numel() if bias is not None else 0)
            promoted_elements = weight_elements + _elements(factors) if promoted else 0
            workspace = (weight_elements + bias_elements) * dtype.itemsize
            workspace += (update_elements + norm_elements + residual_bias_elements + promoted_elements) * itemsize
            return workspace, itemsize

    copies = _weight_copies(layer)
    wrapped = isinstance(layer, SwappedHalvesLayerPatch)
    leaf = layer.layer if wrapped else layer
    if not isinstance(leaf, WeightDecomposedLayer) or dtype not in (torch.bfloat16, torch.float16):
        return copies * weight_elements * dtype.itemsize, dtype.itemsize

    # The sidecar's original base and any swapped input are still in the inference dtype.
    # DoRA widens the base, up and down, and computes the delta, direction, norm workspace
    # and residual in FP32. A subsequent layer may run while an FP32 residual is still live.
    base_copies = 1 + wrapped
    fp32 = torch.float32.itemsize
    matrix_bytes = weight_elements * (base_copies * dtype.itemsize + (copies - base_copies + 1) * fp32)
    if isinstance(leaf, FactorizedDoRALayer):
        factor_elements = _elements(leaf.layer)
    else:
        assert isinstance(leaf, DoRALayer)
        factor_elements = leaf.up.numel() + leaf.down.numel()
    factor_bytes = factor_elements * fp32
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

    Dense updates use the module's logical input and output widths, including for packed weights.
    The activation estimate pays for the linear's ordinary output.

    The plain LoRAs of a module run as one stack (on a module in RAM one after the other, which needs no more): their
    matmul into the ranks holds a column for every rank of every LoRA at once, and the one out of them accumulates into
    the ordinary output. Every other layer, a low-rank one the stack does not take (a Control LoRA, one with a bias, a
    Tucker core or unequal ranks) included, adds a residual of the output's size. One such residual is reserved
    whatever the layers are.

    Unsupported layers raise KeyError by default. A caller that owns a model-specific dense patch may supply
    its legacy bound as `unsupported_workspace` (workspace bytes, residual bytes per element). Each such
    patch counts toward the shared live-residual limit, including a bias-only patch that returns a zero weight.
    """
    if not layers:
        return 0
    rank = 0
    weight_elements = 0
    dense = []
    bias = getattr(module, "bias", None)
    bias_elements = bias.numel() if bias is not None else 0
    for layer in layers:
        if isinstance(layer, LoRALayer):
            rank += layer.down.shape[0]
        else:
            weight_elements = module.out_features * module.in_features
            try:
                workspace = _weight_workspace_bytes(layer, weight_elements, bias_elements, dtype)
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
        update_bytes += max(workspace for workspace, _ in dense)
        update_bytes += residuals * weight_elements * residual_size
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
      reads the timestep embedding), with as many columns beside it as its low-rank layers have ranks together;
    - for any layer but a low-rank one, the largest dense update workspace in bytes. For DoRA this includes
      the FP32 promotion of a half-precision base and factors. A running sum stays live from the second dense
      patch on the module, and the previous layer's residual can also stay live from the third.

    The bound for the final dense matmul follows from the forward path. The workspace covers the live base
    and aggregate (two compute-dtype weights), or, for promoted DoRA, the base, FP32 aggregate and cast back
    to the compute dtype (two compute-dtype weights plus one FP32 weight). The in-place add needs one
    sidecar output alongside the ordinary output already covered by activations.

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
