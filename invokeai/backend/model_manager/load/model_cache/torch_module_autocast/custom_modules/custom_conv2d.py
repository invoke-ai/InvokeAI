import copy

import torch

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_module_mixin import (
    CustomModuleMixin,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.utils import (
    add_nullable_tensors,
)
from invokeai.backend.patches.layers.base_layer_patch import BaseLayerPatch
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.layers.region_masked_layer_patch import RegionMaskedLayerPatch
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor
from invokeai.backend.util.cast_to_device import cast_to_device


class CustomConv2d(torch.nn.Conv2d, CustomModuleMixin):
    supports_region_masked_patches = True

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

    def _autocast_forward_with_patches(self, input: torch.Tensor) -> torch.Tensor:
        weight = self._cast_tensor_for_input(self.weight, input)
        bias = self._cast_tensor_for_input(self.bias, input)

        # A region-masked patch is not part of the weight: its residual is computed and masked separately.
        unmasked: list[tuple[BaseLayerPatch, float]] = []
        masked: list[tuple[RegionMaskedLayerPatch, float]] = []
        for patch, patch_weight in self._patches_and_weights:
            if isinstance(patch, RegionMaskedLayerPatch):
                masked.append((patch, patch_weight))
            else:
                unmasked.append((patch, patch_weight))

        patched_weight, patched_bias = weight, bias
        if unmasked:
            residual_weight, residual_bias = self._aggregated_residual(input, weight, bias, unmasked)
            patched_weight = add_nullable_tensors(weight, residual_weight)
            patched_bias = add_nullable_tensors(bias, residual_bias)
        output = self._conv_forward(input, patched_weight, patched_bias)

        for patch, patch_weight in masked:
            residual = self._masked_patch_residual(input, weight, bias, patch, patch_weight)
            # The residual is a fresh tensor, and in place keeps it the only one beside the output.
            residual *= patch.mask.for_output(residual)
            output += residual
        return output

    def _aggregated_residual(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        patches_and_weights: list[tuple[BaseLayerPatch, float]],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The weight and bias updates the patches add up to."""
        # Prepare the original parameters for the patch aggregation.
        orig_params = {"weight": weight, "bias": bias}
        # Filter out None values.
        orig_params = {k: v for k, v in orig_params.items() if v is not None}

        aggregated_param_residuals = self._aggregate_patch_parameters(
            patches_and_weights=patches_and_weights,
            orig_params=orig_params,
            device=input.device,
        )

        residual_weight = self._cast_tensor_for_input(aggregated_param_residuals.get("weight", None), input)
        residual_bias = self._cast_tensor_for_input(aggregated_param_residuals.get("bias", None), input)
        return residual_weight, residual_bias

    def _masked_patch_residual(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        patch: RegionMaskedLayerPatch,
        patch_weight: float,
    ) -> torch.Tensor:
        """The output residual of one masked patch, before the mask."""
        # Shallow copy the patch so that we can cast it to the target device without modifying the original patch.
        layer = copy.copy(patch.layer)
        layer.to(input.device)

        if isinstance(layer, LoRALayer) and self._has_low_rank_path(layer):
            layer.to(dtype=input.dtype)
            rank = layer.down.shape[0]
            # `_conv_forward` carries the module's stride and padding, and Seamless replaces it.
            x = self._conv_forward(input, layer.down.reshape(rank, self.in_channels, *self.kernel_size), None)
            lora_bias = layer.bias
            if lora_bias is not None:
                lora_bias = (lora_bias.to_dense() if lora_bias.is_sparse else lora_bias).reshape(self.out_channels)
            x = torch.nn.functional.conv2d(x, layer.up.reshape(self.out_channels, rank, 1, 1), lora_bias)
            x *= patch_weight * layer.scale()
            return x

        residual_weight, residual_bias = self._aggregated_residual(input, weight, bias, [(layer, patch_weight)])
        if residual_weight is None:
            residual_weight = torch.zeros_like(weight)
        return self._conv_forward(input, residual_weight, residual_bias)

    def _has_low_rank_path(self, layer: LoRALayer) -> bool:
        """Whether `layer` is a down convolution with this module's kernel followed by a 1x1 up convolution."""
        rank = layer.down.shape[0]
        return (
            layer.mid is None
            and self.groups == 1
            and layer.are_ranks_equal
            and layer.down.numel() == rank * self.in_channels * self.kernel_size[0] * self.kernel_size[1]
            and layer.up.numel() == self.out_channels * rank
        )

    def _autocast_forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self._cast_tensor_for_input(self.weight, input)
        bias = self._cast_tensor_for_input(self.bias, input)
        return self._conv_forward(input, weight, bias)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if len(self._patches_and_weights) > 0:
            return self._autocast_forward_with_patches(input)
        elif self._device_autocasting_enabled:
            return self._autocast_forward(input)
        elif input.is_floating_point() and (
            (
                self.weight.is_floating_point()
                and not isinstance(self.weight, (GGMLTensor, SDNQTensor))
                and self.weight.dtype != input.dtype
            )
            or (
                self.bias is not None
                and self.bias.is_floating_point()
                and not isinstance(self.bias, (GGMLTensor, SDNQTensor))
                and self.bias.dtype != input.dtype
            )
        ):
            weight = self._cast_tensor_for_input(self.weight, input)
            bias = self._cast_tensor_for_input(self.bias, input)
            return self._conv_forward(input, weight, bias)
        else:
            return super().forward(input)
