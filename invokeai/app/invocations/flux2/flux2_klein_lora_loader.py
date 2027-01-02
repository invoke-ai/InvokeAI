"""FLUX.2 Klein LoRA Loader Invocation.

Applies LoRA models to a FLUX.2 Klein transformer and/or Qwen3 text encoder.
Unlike standard FLUX which uses CLIP+T5, Klein uses only Qwen3 for text encoding.
"""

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
from invokeai.backend.model_manager.taxonomy import BaseModelType, Flux2VariantType, ModelType


def _assert_not_dev_lora(context: InvocationContext, lora_config) -> None:
    """Reject a FLUX.2 [dev] LoRA applied via the FLUX.2 Klein loaders.

    A dev LoRA (hidden 5120/6144) on a Klein transformer/encoder (hidden 3072/4096) is
    guaranteed to raise a shape-mismatch ``RuntimeError`` during denoise. Fail fast here,
    independent of which input the LoRA is wired to. (The frontend filters these out before
    they reach the graph; this is the backstop for hand-built workflow graphs.) Intra-Klein
    4B-vs-9B mismatches remain a soft warning below.
    """
    if getattr(lora_config, "variant", None) == Flux2VariantType.Dev:
        raise ValueError(
            f"LoRA '{lora_config.name}' is a FLUX.2 [dev] LoRA and cannot be applied via the "
            "FLUX.2 Klein LoRA loader. Use the FLUX.2 [dev] LoRA loader for dev LoRAs."
        )


def _warn_on_variant_mismatch(context: InvocationContext, lora_config, transformer: Optional[TransformerField]) -> None:
    """Warn if a Klein LoRA's variant is not the transformer's (4B against 9B)."""
    lora_variant = getattr(lora_config, "variant", None)
    if not lora_variant or transformer is None:
        return
    transformer_variant = getattr(context.models.get_config(transformer.transformer.key), "variant", None)
    if transformer_variant and lora_variant != transformer_variant:
        context.logger.warning(
            f"LoRA variant mismatch: LoRA '{lora_config.name}' is for {lora_variant.value} "
            f"but transformer is {transformer_variant.value}. This may cause shape errors."
        )


@invocation_output("flux2_klein_lora_loader_output")
class Flux2KleinLoRALoaderOutput(BaseInvocationOutput):
    """FLUX.2 Klein LoRA Loader Output"""

    transformer: Optional[TransformerField] = OutputField(
        default=None, description=FieldDescriptions.transformer, title="Transformer"
    )
    qwen3_encoder: Optional[Qwen3EncoderField] = OutputField(
        default=None, description=FieldDescriptions.qwen3_encoder, title="Qwen3 Encoder"
    )


@invocation(
    "flux2_klein_lora_loader",
    title="Apply LoRA - Flux2 Klein",
    tags=["lora", "model", "flux", "klein", "flux2"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class Flux2KleinLoRALoaderInvocation(BaseInvocation):
    """Apply a LoRA model to a FLUX.2 Klein transformer and/or Qwen3 text encoder."""

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_base=BaseModelType.Flux2,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=0.75, description=FieldDescriptions.lora_weight)
    transformer: TransformerField | None = InputField(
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

    def invoke(self, context: InvocationContext) -> Flux2KleinLoRALoaderOutput:
        lora_key = self.lora.key

        if not context.models.exists(lora_key):
            raise ValueError(f"Unknown lora: {lora_key}!")

        lora_config = context.models.get_config(lora_key)
        # Reject cross-family (dev) LoRAs regardless of which input they're wired to.
        _assert_not_dev_lora(context, lora_config)

        _warn_on_variant_mismatch(context, lora_config, self.transformer)

        # Check for existing LoRAs with the same key.
        if self.transformer and any(lora.lora.key == lora_key for lora in self.transformer.loras):
            raise ValueError(f'LoRA "{lora_key}" already applied to transformer.')
        if self.qwen3_encoder and any(lora.lora.key == lora_key for lora in self.qwen3_encoder.loras):
            raise ValueError(f'LoRA "{lora_key}" already applied to Qwen3 encoder.')

        output = Flux2KleinLoRALoaderOutput()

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
    "flux2_klein_regional_lora_loader",
    title="Apply Regional LoRA - Flux2 Klein",
    tags=["lora", "model", "regional", "flux", "klein", "flux2"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class Flux2KleinRegionalLoRALoaderInvocation(BaseInvocation):
    """Applies a LoRA to the region of the image that the mask selects.

    The transformer applies the LoRA inside the mask and to the text of prompts that lie in it. The text encoder has no
    image position, so the LoRA applies to all of what it encodes: wire the encoder output into the prompt node of this
    region, not into other prompts. Give the region a prompt with the same mask: without one the LoRA hardly acts.
    """

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_base=BaseModelType.Flux2,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=0.75, description=FieldDescriptions.lora_weight)
    mask: TensorField = InputField(description="The region the LoRA applies to.", input=Input.Connection)
    transformer: TransformerField | None = InputField(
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

    def invoke(self, context: InvocationContext) -> Flux2KleinLoRALoaderOutput:
        lora_key = self.lora.key

        if not context.models.exists(lora_key):
            raise ValueError(f"Unknown lora: {lora_key}!")
        check_regional_lora_family(
            BaseModelType.Flux2,
            lora=self.lora,
            model=None if self.transformer is None else self.transformer.transformer,
        )
        lora_config = context.models.get_config(lora_key)
        _assert_not_dev_lora(context, lora_config)
        _warn_on_variant_mismatch(context, lora_config, self.transformer)
        if self.qwen3_encoder and any(lora.lora.key == lora_key for lora in self.qwen3_encoder.loras):
            raise ValueError(f'LoRA "{lora_key}" already applied to Qwen3 encoder.')

        output = Flux2KleinLoRALoaderOutput()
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
    "flux2_klein_lora_collection_loader",
    title="Apply LoRA Collection - Flux2 Klein",
    tags=["lora", "model", "flux", "klein", "flux2"],
    category="model",
    version="1.0.1",
    classification=Classification.Prototype,
)
class Flux2KleinLoRACollectionLoader(BaseInvocation):
    """Applies a collection of LoRAs to a FLUX.2 Klein transformer and/or Qwen3 text encoder."""

    loras: Optional[LoRAField | list[LoRAField]] = InputField(
        default=None,
        description="LoRA models and weights. May be a single LoRA or collection.",
        title="LoRAs",
        ui_model_base=[BaseModelType.Flux2],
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

    def invoke(self, context: InvocationContext) -> Flux2KleinLoRALoaderOutput:
        output = Flux2KleinLoRALoaderOutput()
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

            if lora.lora.base is not BaseModelType.Flux2:
                raise ValueError(
                    f"LoRA '{lora.lora.key}' is for {lora.lora.base.value if lora.lora.base else 'unknown'} models, "
                    "not FLUX.2 Klein models. Ensure you are using a FLUX.2 compatible LoRA."
                )

            lora_config = context.models.get_config(lora.lora.key)
            # Reject cross-family (dev) LoRAs, matching the single-LoRA loader above.
            _assert_not_dev_lora(context, lora_config)

            _warn_on_variant_mismatch(context, lora_config, self.transformer)

            added_loras.append(lora.lora.key)

            if self.transformer is not None and output.transformer is not None:
                output.transformer.loras.append(lora)

            if self.qwen3_encoder is not None and output.qwen3_encoder is not None:
                output.qwen3_encoder.loras.append(lora)

        return output
