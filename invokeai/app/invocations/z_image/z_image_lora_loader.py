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


def _warn_on_variant_mismatch(context: InvocationContext, lora_key: str, transformer: TransformerField | None) -> None:
    """Warn if the LoRA's variant is not the transformer's."""
    lora_config = context.models.get_config(lora_key)
    lora_variant = getattr(lora_config, "variant", None)
    if not lora_variant or transformer is None:
        return
    transformer_variant = getattr(context.models.get_config(transformer.transformer.key), "variant", None)
    if transformer_variant and lora_variant != transformer_variant:
        context.logger.warning(
            f"LoRA variant mismatch: LoRA '{lora_config.name}' is for {lora_variant.value} "
            f"but transformer is {transformer_variant.value}. This may cause unexpected results."
        )


@invocation_output("z_image_lora_loader_output")
class ZImageLoRALoaderOutput(BaseInvocationOutput):
    """Z-Image LoRA Loader Output"""

    transformer: Optional[TransformerField] = OutputField(
        default=None, description=FieldDescriptions.transformer, title="Z-Image Transformer"
    )
    qwen3_encoder: Optional[Qwen3EncoderField] = OutputField(
        default=None, description=FieldDescriptions.qwen3_encoder, title="Qwen3 Encoder"
    )


@invocation(
    "z_image_lora_loader",
    title="Apply LoRA - Z-Image",
    tags=["lora", "model", "z-image"],
    category="model",
    version="1.0.0",
)
class ZImageLoRALoaderInvocation(BaseInvocation):
    """Apply a LoRA model to a Z-Image transformer and/or Qwen3 text encoder."""

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_base=BaseModelType.ZImage,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=0.75, description=FieldDescriptions.lora_weight)
    transformer: TransformerField | None = InputField(
        default=None,
        description=FieldDescriptions.transformer,
        input=Input.Connection,
        title="Z-Image Transformer",
    )
    qwen3_encoder: Qwen3EncoderField | None = InputField(
        default=None,
        title="Qwen3 Encoder",
        description=FieldDescriptions.qwen3_encoder,
        input=Input.Connection,
    )

    def invoke(self, context: InvocationContext) -> ZImageLoRALoaderOutput:
        lora_key = self.lora.key

        if not context.models.exists(lora_key):
            raise ValueError(f"Unknown lora: {lora_key}!")

        # Check for existing LoRAs with the same key.
        if self.transformer and any(lora.lora.key == lora_key for lora in self.transformer.loras):
            raise ValueError(f'LoRA "{lora_key}" already applied to transformer.')
        if self.qwen3_encoder and any(lora.lora.key == lora_key for lora in self.qwen3_encoder.loras):
            raise ValueError(f'LoRA "{lora_key}" already applied to Qwen3 encoder.')

        _warn_on_variant_mismatch(context, lora_key, self.transformer)

        output = ZImageLoRALoaderOutput()

        # Attach LoRA layers to the models.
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
    "z_image_regional_lora_loader",
    title="Apply Regional LoRA - Z-Image",
    tags=["lora", "model", "regional", "z-image"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class ZImageRegionalLoRALoaderInvocation(BaseInvocation):
    """Applies a LoRA to the region of the image that the mask selects.

    The transformer applies the LoRA inside the mask and to the text of prompts that lie in it. The text encoder has no
    image position, so the LoRA applies to all of what it encodes: wire the encoder output into the prompt node of this
    region, not into other prompts. Give the region a prompt with the same mask: without one the LoRA is weaker in the
    region and its style spreads to the rest of the image.

    The region is kept apart from the rest of the image, or the LoRA would hardly act. Transition softens the border;
    Separation is the share of the steps in which the region is kept apart. Where two regions overlap, the picture flows
    from one into the other; a region lying mostly inside a larger one stays apart. In a small region the LoRA may not
    take on with every seed; a higher weight helps.
    """

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_base=BaseModelType.ZImage,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=0.75, description=FieldDescriptions.lora_weight)
    mask: TensorField = InputField(description="The region the LoRA applies to.", input=Input.Connection)
    transition: float = InputField(
        default=0.1,
        ge=0,
        le=1,
        title="Transition",
        description="How far the soft border reaches to each side, as a share of the region's depth: the distance from "
        "its border to its farthest point. 0 is a hard edge.",
    )
    separation: float = InputField(
        default=1.0,
        ge=0,
        le=1,
        title="Separation",
        description="Share of the steps, from the first, in which the region is kept apart from the rest of the image. "
        "Lower values let it share light and background; 0 leaves the LoRA weak on a part of the image.",
    )
    transformer: TransformerField | None = InputField(
        default=None,
        description=FieldDescriptions.transformer,
        input=Input.Connection,
        title="Z-Image Transformer",
    )
    qwen3_encoder: Qwen3EncoderField | None = InputField(
        default=None,
        title="Qwen3 Encoder",
        description=FieldDescriptions.qwen3_encoder,
        input=Input.Connection,
    )

    def invoke(self, context: InvocationContext) -> ZImageLoRALoaderOutput:
        lora_key = self.lora.key

        if not context.models.exists(lora_key):
            raise ValueError(f"Unknown lora: {lora_key}!")
        check_regional_lora_family(
            BaseModelType.ZImage,
            lora=self.lora,
            model=None if self.transformer is None else self.transformer.transformer,
        )
        stored_config = context.models.get_config(lora_key)
        if stored_config.base is not BaseModelType.ZImage or stored_config.type is not ModelType.LoRA:
            raise ValueError(f"Model '{lora_key}' is not a Z-Image LoRA.")
        if self.qwen3_encoder and any(lora.lora.key == lora_key for lora in self.qwen3_encoder.loras):
            raise ValueError(f'LoRA "{lora_key}" already applied to Qwen3 encoder.')
        _warn_on_variant_mismatch(context, lora_key, self.transformer)

        output = ZImageLoRALoaderOutput()
        if self.transformer is not None:
            output.transformer = self.transformer.model_copy(deep=True)
            output.transformer.regional_loras.append(
                RegionalLoRAField(
                    lora=self.lora,
                    weight=self.weight,
                    mask=self.mask,
                    transition=self.transition,
                    separation=self.separation,
                )
            )
        if self.qwen3_encoder is not None:
            output.qwen3_encoder = self.qwen3_encoder.model_copy(deep=True)
            output.qwen3_encoder.loras.append(LoRAField(lora=self.lora, weight=self.weight))
        return output


@invocation(
    "z_image_lora_collection_loader",
    title="Apply LoRA Collection - Z-Image",
    tags=["lora", "model", "z-image"],
    category="model",
    version="1.0.1",
)
class ZImageLoRACollectionLoader(BaseInvocation):
    """Applies a collection of LoRAs to a Z-Image transformer."""

    loras: Optional[LoRAField | list[LoRAField]] = InputField(
        default=None,
        description="LoRA models and weights. May be a single LoRA or collection.",
        title="LoRAs",
        ui_model_base=[BaseModelType.ZImage],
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

    def invoke(self, context: InvocationContext) -> ZImageLoRALoaderOutput:
        output = ZImageLoRALoaderOutput()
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
                raise Exception(f"Unknown lora: {lora.lora.key}!")

            if lora.lora.base is not BaseModelType.ZImage:
                raise ValueError(
                    f"LoRA '{lora.lora.key}' is for {lora.lora.base.value if lora.lora.base else 'unknown'} models, "
                    "not Z-Image models. Ensure you are using a Z-Image compatible LoRA."
                )

            _warn_on_variant_mismatch(context, lora.lora.key, self.transformer)

            added_loras.append(lora.lora.key)

            if self.transformer is not None and output.transformer is not None:
                output.transformer.loras.append(lora)

            if self.qwen3_encoder is not None and output.qwen3_encoder is not None:
                output.qwen3_encoder.loras.append(lora)

        return output
