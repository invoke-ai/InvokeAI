import copy

import torch

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_module_mixin import (
    CustomModuleMixin,
)
from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.flux_control_lora_layer import FluxControlLoRALayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.layers.lora_stack_layer import LoRAStackLayer
from invokeai.backend.patches.layers.region_masked_layer_patch import RegionMaskedLayerPatch
from invokeai.backend.quantization.fp8_scaled import (
    FP8_DTYPE,
    dequantize_generated_fp8_weight,
    dequantize_weight,
    device_supports_fp8_matmul,
    is_fp8_matmul_enabled,
    scaled_mm_linear,
)
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor
from invokeai.backend.util.cast_to_device import cast_to_device


def linear_lora_forward(input: torch.Tensor, lora_layer: LoRALayer, lora_weight: float) -> torch.Tensor:
    """An optimized implementation of the residual calculation for a sidecar linear LoRALayer."""
    # As in merging: factors saved for a 1x1 convolution have two trailing dimensions.
    up, mid, down = (
        None if factor is None else factor.reshape(factor.shape[0], -1) if factor.ndim == 4 else factor
        for factor in (lora_layer.up, lora_layer.mid, lora_layer.down)
    )
    bias = lora_layer.bias
    if bias is not None and bias.is_sparse:
        # LyCORIS' extract_diff writes a sparse residual in the shape of the weight, which is no module bias. The
        # reshape raises for it, as merging does, where a square one would be added to the tokens one by one.
        bias = bias.to_dense().reshape(up.shape[0])

    # up matrix and down matrix have different ranks so we can't simply multiply them
    if mid is None and up.shape[1] != down.shape[0]:
        x = torch.nn.functional.linear(input, lora_layer.fuse_weights(up, down), bias=bias)
        x *= lora_weight * lora_layer.scale()
        return x

    x = torch.nn.functional.linear(input, down)
    if mid is not None:
        x = torch.nn.functional.linear(x, mid)
    x = torch.nn.functional.linear(x, up, bias=bias)
    x *= lora_weight * lora_layer.scale()
    return x


def _aggregated_linear_residual(
    orig_module: torch.nn.Linear, input: torch.Tensor, patches_and_weights: list[tuple[BaseLayerPatch, float]]
) -> torch.Tensor:
    """The residual of patches that have no optimized implementation, from the weight update they add up to."""
    weight, bias = orig_module._cast_weight_bias_for_input(input)
    # Prepare the original parameters for the patch aggregation.
    orig_params = {"weight": weight, "bias": bias}
    # Filter out None values.
    orig_params = {k: v for k, v in orig_params.items() if v is not None}

    aggregated_param_residuals = orig_module._aggregate_patch_parameters(
        patches_and_weights, orig_params=orig_params, device=input.device
    )
    residual_weight = orig_module._cast_tensor_for_input(aggregated_param_residuals["weight"], input)
    residual_bias = orig_module._cast_tensor_for_input(aggregated_param_residuals.get("bias", None), input)
    assert residual_weight is not None
    return torch.nn.functional.linear(input, residual_weight, residual_bias)


def add_lora_stack_(output: torch.Tensor, input: torch.Tensor, stack: LoRAStackLayer) -> None:
    """Add the residual of a stack of LoRAs onto the output of the linear layer they patch, in place."""
    # One column per rank, small beside the output. The LoRAs are weighted here, each over its own ranks, and not by the
    # `alpha` of `addmm_`: MPS, and CUDA with fp16 accumulation, round that to the compute dtype, by up to 0.4% in bf16.
    hidden = torch.nn.functional.linear(input, stack.down)
    hidden *= stack.rank_scales
    for mask, start, stop in stack.masks:
        # The up matmul works token by token, so this masks the residual of the one LoRA that owns these columns.
        hidden[..., start:stop].mul_(mask.for_output(output))

    if output.dtype == hidden.dtype == stack.up.dtype:
        # The up matmul accumulates into the output, so no residual of its size is allocated, scaled or added.
        output.view(-1, output.shape[-1]).addmm_(hidden.view(-1, hidden.shape[-1]), stack.up.T)
    else:
        # `addmm_` takes one dtype. Under autocast the output's is not the factors'.
        output += torch.nn.functional.linear(hidden, stack.up)


def autocast_linear_forward_sidecar_patches(
    orig_module: torch.nn.Linear, input: torch.Tensor, patches_and_weights: list[tuple[BaseLayerPatch, float]]
) -> torch.Tensor:
    """A function that runs a linear layer (quantized or non-quantized) with sidecar patches for a linear layer.
    Compatible with both quantized and non-quantized Linear layers.
    """
    # First, apply the original linear layer.
    # NOTE: We slice the input to match the original weight shape in order to work with FluxControlLoRAs, which
    # change the linear layer's in_features.
    orig_input = input
    input = orig_input[..., : orig_module.in_features]
    output = orig_module._autocast_forward(input)

    # Then, apply layers for which we have optimized implementations.
    unprocessed_patches_and_weights: list[tuple[BaseLayerPatch, float]] = []
    for patch, patch_weight in patches_and_weights:
        # Shallow copy the patch so that we can cast it to the target device without modifying the original patch.
        region_mask = None
        if isinstance(patch, RegionMaskedLayerPatch):
            region_mask, patch = patch.mask, patch.layer
        patch = copy.copy(patch)
        patch.to(input.device)

        if isinstance(patch, (LoRALayer, LoRAStackLayer)):
            # The patcher casts patches to the model's compute dtype, but an fp32 module in a bf16 model (e.g. MiniMax
            # H3's patch projections) still receives fp32 input, and F.linear refuses mixed dtypes. Other patches are
            # aggregated in their own dtype below and cast afterwards.
            patch.to(dtype=input.dtype)

        if region_mask is not None:
            # Masked on its own: the mask belongs to this patch only.
            if isinstance(patch, LoRALayer):
                residual = linear_lora_forward(input, patch, patch_weight)
            else:
                residual = _aggregated_linear_residual(orig_module, input, [(patch, patch_weight)])
            # The residual is a fresh tensor, and in place keeps it the only one beside the output.
            residual *= region_mask.for_output(residual)
            output += residual
        elif isinstance(patch, LoRAStackLayer):
            add_lora_stack_(output, input, patch)
        elif isinstance(patch, FluxControlLoRALayer):
            # Note that we use the original input here, not the sliced input.
            output += linear_lora_forward(orig_input, patch, patch_weight)
        elif isinstance(patch, LoRALayer):
            output += linear_lora_forward(input, patch, patch_weight)
        else:
            unprocessed_patches_and_weights.append((patch, patch_weight))

    # Finally, apply any remaining patches.
    if len(unprocessed_patches_and_weights) > 0:
        output += _aggregated_linear_residual(orig_module, input, unprocessed_patches_and_weights)

    return output


class CustomLinear(torch.nn.Linear, CustomModuleMixin):
    supports_region_masked_patches = True
    supports_lora_stack = True

    def _generated_fp8_weight_scale(self) -> torch.Tensor:
        scale = self._buffers.get("weight_scale")
        if (
            scale is None
            or scale.dtype is not torch.float32
            or scale.numel() != 1
            or "weight_scale" not in self._non_persistent_buffers_set
        ):
            raise RuntimeError("A generated scaled fp8 Linear must retain its non-persistent FP32 scalar scale.")
        if getattr(self, "input_scale", None) is not None:
            raise RuntimeError("A generated scaled fp8 Linear cannot have a calibrated input_scale.")
        return scale

    def _apply(self, fn, recurse=True):
        if not getattr(self, "_fp8_generated", False):
            return super()._apply(fn, recurse=recurse)

        weight = self.weight.detach()
        if weight.dtype is not FP8_DTYPE:
            raise RuntimeError("A generated scaled fp8 Linear must retain its FP8 weight storage.")
        scale = self._generated_fp8_weight_scale()

        result = super()._apply(fn, recurse=recurse)
        if self.weight.dtype is not FP8_DTYPE:
            self.weight.data = weight.to(device=self.weight.device)
        current_scale = self._buffers["weight_scale"]
        if current_scale.dtype is not torch.float32:
            self._buffers["weight_scale"] = scale.to(device=current_scale.device, dtype=torch.float32)
        return result

    def _cast_tensor_for_input(self, tensor: torch.Tensor | None, input: torch.Tensor) -> torch.Tensor | None:
        tensor = cast_to_device(tensor, input.device)
        if (
            tensor is not None
            and input.is_floating_point()
            and tensor.is_floating_point()
            and not isinstance(tensor, (GGMLTensor, SDNQTensor))
            and tensor.dtype != input.dtype
        ):
            tensor = tensor.to(dtype=input.dtype)
        return tensor

    def _cast_weight_bias_for_input(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight = cast_to_device(self.weight, input.device)
        assert weight is not None
        generated = getattr(self, "_fp8_generated", False)
        if generated:
            if weight.dtype is not FP8_DTYPE:
                raise RuntimeError("A generated scaled fp8 Linear lost its FP8 weight storage.")
            scale = cast_to_device(self._generated_fp8_weight_scale(), input.device)
            weight = dequantize_generated_fp8_weight(weight, scale, input.dtype)
        elif weight.dtype == FP8_DTYPE:
            # A scaled fp8 weight must never be cast with a plain `.to(dtype)`: that drops the
            # scale and yields a wrongly-scaled weight. `weight_scale` is None for fp8 weights that
            # carry no scale (e.g. produced by fp8_storage layerwise casting), where a plain cast
            # is correct.
            weight = dequantize_weight(weight, self._fp8_weight_scale(input.device), input.dtype)
        else:
            weight = self._cast_tensor_for_input(weight, input)
        bias = self._cast_tensor_for_input(self.bias, input)
        assert weight is not None
        return weight, bias

    def _fp8_weight_scale(self, device: torch.device) -> torch.Tensor | None:
        scale = getattr(self, "weight_scale", None)
        return cast_to_device(scale, device) if scale is not None else None

    def _can_use_fp8_matmul(self, input: torch.Tensor) -> bool:
        """Whether this forward may run on the fp8 tensor cores.

        Every condition is a hard requirement of `torch._scaled_mm` or an explicit instruction from
        the checkpoint producer. Device or shape misses fall back to dequantization. A broken
        generated scale contract raises because its weight cannot be decoded safely.
        """
        if not is_fp8_matmul_enabled():
            return False
        if self.weight.dtype != FP8_DTYPE or not input.is_floating_point():
            return False
        if getattr(self, "_fp8_full_precision_matmul", False):
            # The producer measured this layer as unsafe to multiply in fp8.
            return False
        if not device_supports_fp8_matmul(input.device):
            return False
        if self.in_features % 16 != 0 or self.out_features % 16 != 0:
            return False
        # Partial loading may leave the weight on the CPU; _scaled_mm needs both operands co-located.
        if self.weight.device != input.device:
            return False
        if getattr(self, "_fp8_generated", False):
            self._generated_fp8_weight_scale()
        return True

    def _maybe_fp8_forward(self, input: torch.Tensor) -> torch.Tensor | None:
        """Run the fp8 matmul if this module and input allow it, else None so callers fall back."""
        if not self._can_use_fp8_matmul(input):
            return None
        input_scale = cast_to_device(getattr(self, "input_scale", None), input.device)
        return scaled_mm_linear(
            input,
            self.weight,
            self._fp8_weight_scale(input.device),
            cast_to_device(self.bias, input.device),
            input_scale=input_scale,
            input_scale_validated=(
                getattr(self, "_fp8_input_scale_validated", False)
                and input_scale is not None
                and input_scale.dtype is torch.float32
            ),
        )

    def _autocast_forward_with_patches(self, input: torch.Tensor) -> torch.Tensor:
        return autocast_linear_forward_sidecar_patches(self, input, self._patches_and_weights)

    def _autocast_forward(self, input: torch.Tensor) -> torch.Tensor:
        out = self._maybe_fp8_forward(input)
        if out is not None:
            return out
        weight, bias = self._cast_weight_bias_for_input(input)
        return torch.nn.functional.linear(input, weight, bias)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if len(self._patches_and_weights) > 0:
            return self._autocast_forward_with_patches(input)
        # Checked before the autocasting branch on purpose: `apply_custom_layers_to_model` leaves
        # device autocasting *disabled* whenever the model is fully resident, so a check that only
        # lived in `_autocast_forward` would silently never run in the common case.
        fp8_out = self._maybe_fp8_forward(input)
        if fp8_out is not None:
            return fp8_out
        if self._device_autocasting_enabled:
            return self._autocast_forward(input)
        elif input.is_floating_point() and (
            (self.weight.is_floating_point() and self.weight.dtype != input.dtype)
            or (
                self.bias is not None
                and self.bias.is_floating_point()
                and not isinstance(self.bias, (GGMLTensor, SDNQTensor))
                and self.bias.dtype != input.dtype
            )
        ):
            weight, bias = self._cast_weight_bias_for_input(input)
            return torch.nn.functional.linear(input, weight, bias)
        else:
            return super().forward(input)
