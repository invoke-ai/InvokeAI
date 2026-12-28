from collections.abc import Iterable, Iterator

from invokeai.app.invocations.model import LoRAField
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.patches.layer_patcher import PatchSpec
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw


def iter_encoder_loras(context: InvocationContext, loras: Iterable[LoRAField]) -> Iterator[tuple[LoRAField, PatchSpec]]:
    """Load each LoRA as it is asked for, paired with the field that named it."""
    for lora in loras:
        lora_info = context.models.load(lora.lora)
        if not isinstance(lora_info.model, ModelPatchRaw):
            raise TypeError(
                f"Expected ModelPatchRaw for LoRA '{lora.lora.key}', got {type(lora_info.model).__name__}. "
                "The LoRA model may be corrupted or incompatible."
            )
        yield lora, (lora_info.model, lora.weight, lora_info.model_in_ram())
