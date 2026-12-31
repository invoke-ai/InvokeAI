from typing import Optional

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    Classification,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.fields import FieldDescriptions, Input, InputField, OutputField
from invokeai.app.invocations.metadata import LoRAMetadataField
from invokeai.app.invocations.model import LoRAField, ModelIdentifierField, TransformerField
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType


def _require_minimax_h3_image_lora(context: InvocationContext, lora_key: str) -> None:
    """Only the config the key actually resolves to is authoritative: the identifier's own base/type fields are
    client-supplied, so a hand-authored workflow could label any model key as a LoRA and reach model patching."""
    if not context.models.exists(lora_key):
        raise ValueError(f"Unknown lora: {lora_key}!")
    stored_config = context.models.get_config(lora_key)
    if stored_config.type is not ModelType.LoRA or stored_config.base is not BaseModelType.MiniMaxH3Image:
        raise ValueError(
            f"Model '{lora_key}' is not a MiniMax-H3-Image LoRA (resolved to "
            f"type={getattr(stored_config.type, 'value', stored_config.type)}, "
            f"base={getattr(stored_config.base, 'value', stored_config.base)})."
        )


@invocation_output("minimax_h3_image_lora_loader_output")
class MiniMaxH3ImageLoRALoaderOutput(BaseInvocationOutput):
    """MiniMax-H3-Image LoRA loader output."""

    transformer: Optional[TransformerField] = OutputField(
        default=None, description=FieldDescriptions.transformer, title="Transformer"
    )
    # The transformer field carries LoRAField entries, which metadata cannot consume (different shape, different key
    # names). This echoes the same LoRA in the shape core_metadata.loras wants.
    lora_metadata: LoRAMetadataField = OutputField(
        description="The applied LoRA, in the shape Core Metadata's `loras` field takes.",
        title="LoRA Metadata",
    )


@invocation_output("minimax_h3_image_lora_collection_loader_output")
class MiniMaxH3ImageLoRACollectionLoaderOutput(BaseInvocationOutput):
    """MiniMax-H3-Image LoRA collection loader output.

    Separate from the single loader's output because a collection applies zero or more LoRAs, so its metadata echo is
    a list, which is what `core_metadata.loras` takes directly.
    """

    transformer: Optional[TransformerField] = OutputField(
        default=None, description=FieldDescriptions.transformer, title="Transformer"
    )
    lora_metadata: list[LoRAMetadataField] = OutputField(
        default=[],
        description="The applied LoRAs, in the shape Core Metadata's `loras` field takes.",
        title="LoRA Metadata",
    )


@invocation(
    "minimax_h3_image_lora_loader",
    title="Apply LoRA - MiniMax-H3-Image",
    tags=["lora", "model", "minimax", "image"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class MiniMaxH3ImageLoRALoaderInvocation(BaseInvocation):
    """Apply a LoRA model to a MiniMax-H3-Image transformer."""

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_base=BaseModelType.MiniMaxH3Image,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=1.0, description=FieldDescriptions.lora_weight)
    transformer: TransformerField = InputField(
        description=FieldDescriptions.transformer,
        input=Input.Connection,
        title="Transformer",
    )

    def invoke(self, context: InvocationContext) -> MiniMaxH3ImageLoRALoaderOutput:
        lora_key = self.lora.key
        _require_minimax_h3_image_lora(context, lora_key)

        if any(lora.lora.key == lora_key for lora in self.transformer.loras):
            raise ValueError(f'LoRA "{lora_key}" already applied to transformer.')

        transformer = self.transformer.model_copy(deep=True)
        transformer.loras.append(LoRAField(lora=self.lora, weight=self.weight))

        return MiniMaxH3ImageLoRALoaderOutput(
            transformer=transformer,
            lora_metadata=LoRAMetadataField(model=self.lora, weight=self.weight),
        )


@invocation(
    "minimax_h3_image_lora_collection_loader",
    title="Apply LoRA Collection - MiniMax-H3-Image",
    tags=["lora", "model", "minimax", "image"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class MiniMaxH3ImageLoRACollectionLoader(BaseInvocation):
    """Apply a collection of LoRAs to a MiniMax-H3-Image transformer."""

    loras: Optional[LoRAField | list[LoRAField]] = InputField(
        default=None,
        description="LoRAs to apply. May be a single LoRA or a collection.",
        title="LoRAs",
        ui_model_base=[BaseModelType.MiniMaxH3Image],
        ui_model_type=ModelType.LoRA,
    )
    transformer: Optional[TransformerField] = InputField(
        default=None,
        description=FieldDescriptions.transformer,
        input=Input.Connection,
        title="Transformer",
    )

    def invoke(self, context: InvocationContext) -> MiniMaxH3ImageLoRACollectionLoaderOutput:
        if self.transformer is None:
            return MiniMaxH3ImageLoRACollectionLoaderOutput()

        transformer = self.transformer.model_copy(deep=True)

        if self.loras is None:
            return MiniMaxH3ImageLoRACollectionLoaderOutput(transformer=transformer)

        lora_metadata: list[LoRAMetadataField] = []
        loras = self.loras if isinstance(self.loras, list) else [self.loras]
        for lora in loras:
            _require_minimax_h3_image_lora(context, lora.lora.key)

            if any(item.lora.key == lora.lora.key for item in transformer.loras):
                continue
            transformer.loras.append(lora)
            lora_metadata.append(LoRAMetadataField(model=lora.lora, weight=lora.weight))

        return MiniMaxH3ImageLoRACollectionLoaderOutput(transformer=transformer, lora_metadata=lora_metadata)
