from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from diffusers import UNet2DConditionModel

from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.stable_diffusion.extensions.base import ExtensionBase
from invokeai.backend.util.fp8 import get_model_compute_dtype

if TYPE_CHECKING:
    from invokeai.app.invocations.model import ModelIdentifierField
    from invokeai.app.services.shared.invocation_context import InvocationContext
    from invokeai.backend.util.original_weights_storage import OriginalWeightsStorage


class LoRAExt(ExtensionBase):
    def __init__(
        self,
        node_context: InvocationContext,
        model_id: ModelIdentifierField,
        weight: float,
    ):
        super().__init__()
        self._node_context = node_context
        self._model_id = model_id
        self._weight = weight

    @contextmanager
    def patch_unet(self, unet: UNet2DConditionModel, original_weights: OriginalWeightsStorage):
        lora_info = self._node_context.models.load(self._model_id)
        assert isinstance(lora_info.model, ModelPatchRaw)
        # FP8 layers still require sidecars. Release those before the LoRA pin, leaving direct
        # weights to the shared extension scope so later LoRAs see earlier changes.
        with LayerPatcher.apply_smart_model_patches(
            model=unet,
            prefix="lora_unet_",
            patches=[(lora_info.model, self._weight, lora_info.model_in_ram())],
            dtype=get_model_compute_dtype(unet),
            force_direct_patching=True,
            admission_device=lora_info.compute_device,
            shared_original_weights=original_weights,
        ):
            yield
