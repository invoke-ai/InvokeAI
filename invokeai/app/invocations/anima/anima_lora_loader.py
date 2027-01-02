from typing import Optional

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    Classification,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.fields import FieldDescriptions, Input, InputField, OutputField, TensorField
from invokeai.app.invocations.model import (
    LoRAField,
    ModelIdentifierField,
    Qwen3EncoderField,
    RegionalLoRAField,
    TransformerField,
    check_regional_lora_family,
)
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType


@invocation_output("anima_lora_loader_output")
class AnimaLoRALoaderOutput(BaseInvocationOutput):
    """Anima LoRA Loader Output"""

    transformer: Optional[TransformerField] = OutputField(
        default=None, description=FieldDescriptions.transformer, title="Anima Transformer"
    )
    qwen3_encoder: Optional[Qwen3EncoderField] = OutputField(
        default=None, description=FieldDescriptions.qwen3_encoder, title="Qwen3 Encoder"
    )


@invocation(
    "anima_lora_loader",
    title="Apply LoRA - Anima",
    tags=["lora", "model", "anima"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class AnimaLoRALoaderInvocation(BaseInvocation):
    """Apply a LoRA model to an Anima transformer and/or Qwen3 text encoder."""

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_base=BaseModelType.Anima,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=0.75, description=FieldDescriptions.lora_weight)
    transformer: TransformerField | None = InputField(
        default=None,
        description=FieldDescriptions.transformer,
        input=Input.Connection,
        title="Anima Transformer",
    )
    qwen3_encoder: Qwen3EncoderField | None = InputField(
        default=None,
        title="Qwen3 Encoder",
        description=FieldDescriptions.qwen3_encoder,
        input=Input.Connection,
    )

    def invoke(self, context: InvocationContext) -> AnimaLoRALoaderOutput:
        lora_key = self.lora.key

        if not context.models.exists(lora_key):
            raise ValueError(f"Unknown lora: {lora_key}!")

        if self.transformer and any(lora.lora.key == lora_key for lora in self.transformer.loras):
            raise ValueError(f'LoRA "{lora_key}" already applied to transformer.')
        if self.qwen3_encoder and any(lora.lora.key == lora_key for lora in self.qwen3_encoder.loras):
            raise ValueError(f'LoRA "{lora_key}" already applied to Qwen3 encoder.')

        output = AnimaLoRALoaderOutput()

        if self.transformer is not None:
            output.transformer = self.transformer.model_copy(deep=True)
            output.transformer.loras.append(
                LoRAField(
                    lora=self.lora,
                    weight=self.weight,
                )
            )
        if self.qwen3_encoder is not None:
            output.qwen3_encoder = self.qwen3_encoder.model_copy(deep=True)
            output.qwen3_encoder.loras.append(
                LoRAField(
                    lora=self.lora,
                    weight=self.weight,
                )
            )

        return output


@invocation(
    "anima_regional_lora_loader",
    title="Apply Regional LoRA - Anima",
    tags=["lora", "model", "regional", "anima"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class AnimaRegionalLoRALoaderInvocation(BaseInvocation):
    """Applies a LoRA to the region of the image that the mask selects.

    The transformer applies the LoRA inside the mask and to the text of prompts that lie in it. The text encoder has no
    image position, so the LoRA applies to all of what it encodes: wire the encoder output into the prompt node of this
    region, not into other prompts. Give the region a prompt with the same mask to tell the model what belongs there:
    the LoRA also acts without one, but more of it reaches the rest of the image.
    """

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_base=BaseModelType.Anima,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=0.75, description=FieldDescriptions.lora_weight)
    mask: TensorField = InputField(description="The region the LoRA applies to.", input=Input.Connection)
    transformer: TransformerField | None = InputField(
        default=None,
        description=FieldDescriptions.transformer,
        input=Input.Connection,
        title="Anima Transformer",
    )
    qwen3_encoder: Qwen3EncoderField | None = InputField(
        default=None,
        title="Qwen3 Encoder",
        description=FieldDescriptions.qwen3_encoder,
        input=Input.Connection,
    )

    def invoke(self, context: InvocationContext) -> AnimaLoRALoaderOutput:
        lora_key = self.lora.key

        if not context.models.exists(lora_key):
            raise ValueError(f"Unknown lora: {lora_key}!")
        check_regional_lora_family(
            BaseModelType.Anima,
            lora=self.lora,
            model=None if self.transformer is None else self.transformer.transformer,
        )
        stored_config = context.models.get_config(lora_key)
        if stored_config.base is not BaseModelType.Anima or stored_config.type is not ModelType.LoRA:
            raise ValueError(f"Model '{lora_key}' is not an Anima LoRA.")
        if self.qwen3_encoder and any(lora.lora.key == lora_key for lora in self.qwen3_encoder.loras):
            raise ValueError(f'LoRA "{lora_key}" already applied to Qwen3 encoder.')

        output = AnimaLoRALoaderOutput()
        if self.transformer is not None:
            output.transformer = self.transformer.model_copy(deep=True)
            output.transformer.regional_loras.append(
                RegionalLoRAField(lora=self.lora, weight=self.weight, mask=self.mask)
            )
        if self.qwen3_encoder is not None:
            output.qwen3_encoder = self.qwen3_encoder.model_copy(deep=True)
            output.qwen3_encoder.loras.append(LoRAField(lora=self.lora, weight=self.weight))
        return output


@invocation(
    "anima_lora_collection_loader",
    title="Apply LoRA Collection - Anima",
    tags=["lora", "model", "anima"],
    category="model",
    version="1.0.1",
    classification=Classification.Prototype,
)
class AnimaLoRACollectionLoader(BaseInvocation):
    """Applies a collection of LoRAs to an Anima transformer."""

    loras: Optional[LoRAField | list[LoRAField]] = InputField(
        default=None,
        description="LoRA models and weights. May be a single LoRA or collection.",
        title="LoRAs",
        ui_model_base=[BaseModelType.Anima],
        ui_model_type=ModelType.LoRA,
    )

    transformer: Optional[TransformerField] = InputField(
        default=None,
        description=FieldDescriptions.transformer,
        input=Input.Connection,
        title="Transformer",
    )
    qwen3_encoder: Qwen3EncoderField | None = InputField(
        default=None,
        title="Qwen3 Encoder",
        description=FieldDescriptions.qwen3_encoder,
        input=Input.Connection,
    )

    def invoke(self, context: InvocationContext) -> AnimaLoRALoaderOutput:
        output = AnimaLoRALoaderOutput()

        if self.loras is None:
            if self.transformer is not None:
                output.transformer = self.transformer.model_copy(deep=True)
            if self.qwen3_encoder is not None:
                output.qwen3_encoder = self.qwen3_encoder.model_copy(deep=True)
            return output

        loras = self.loras if isinstance(self.loras, list) else [self.loras]
        added_loras: list[str] = []

        if self.transformer is not None:
            output.transformer = self.transformer.model_copy(deep=True)

        if self.qwen3_encoder is not None:
            output.qwen3_encoder = self.qwen3_encoder.model_copy(deep=True)

        for lora in loras:
            if lora is None:
                continue
            if lora.lora.key in added_loras:
                continue

            if not context.models.exists(lora.lora.key):
                raise ValueError(f"Unknown lora: {lora.lora.key}!")

            if lora.lora.base is not BaseModelType.Anima:
                raise ValueError(
                    f"LoRA '{lora.lora.key}' is for {lora.lora.base.value if lora.lora.base else 'unknown'} models, "
                    "not Anima models. Ensure you are using an Anima compatible LoRA."
                )

            added_loras.append(lora.lora.key)

            if self.transformer is not None and output.transformer is not None:
                output.transformer.loras.append(lora)

            if self.qwen3_encoder is not None and output.qwen3_encoder is not None:
                output.qwen3_encoder.loras.append(lora)

        return output
