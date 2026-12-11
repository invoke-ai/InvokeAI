from typing import Optional

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    Classification,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.fields import FieldDescriptions, Input, InputField, OutputField
from invokeai.app.invocations.model import (
    MiniMaxH3TextEncoderField,
    ModelIdentifierField,
    TransformerField,
    VAEField,
)
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, SubModelType

_COMPONENTS_STARTER = "minimax_h3_image_components"
_TRANSFORMER_STARTER = "minimax_h3_image_int8_transformer"
_ENCODER_STARTER = "minimax_h3_int8_text_encoder"


@invocation_output("minimax_h3_image_model_loader_output")
class MiniMaxH3ImageModelLoaderOutput(BaseInvocationOutput):
    """MiniMax-H3-Image model loader output."""

    transformer: TransformerField = OutputField(description=FieldDescriptions.transformer, title="Transformer")
    text_encoder: MiniMaxH3TextEncoderField = OutputField(
        description=FieldDescriptions.minimax_h3_text_encoder, title="Qwen3-VL Encoder"
    )
    vae: VAEField = OutputField(description=FieldDescriptions.vae, title="VAE")


def _is_diffusers_main(config: AnyModelConfig) -> bool:
    return (
        config.base is BaseModelType.MiniMaxH3Image
        and config.type is ModelType.Main
        and config.format is ModelFormat.Diffusers
    )


def _has_submodel(config: AnyModelConfig, submodel_type: SubModelType) -> bool:
    return submodel_type in (getattr(config, "submodels", None) or {})


@invocation(
    "minimax_h3_image_model_loader",
    title="Main Model - MiniMax-H3-Image",
    tags=["model", "minimax", "image"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class MiniMaxH3ImageModelLoaderInvocation(BaseInvocation):
    """Loads a MiniMax-H3-Image model, outputting its submodels.

    The transformer comes from the Model. The VAE, tokenizer and processor come from the Model when it is a
    diffusers folder, else from the Component Source. The Qwen3-VL-32B text encoder is the one of MiniMax H3 video:
    the explicit encoder if given, else the one the Model or the Component Source carries.
    """

    model: ModelIdentifierField = InputField(
        description="MiniMax-H3-Image model (Transformer) to load: the diffusers folder, or the single-file "
        "transformer (e.g. the pruned int8 repack).",
        input=Input.Direct,
        ui_model_base=BaseModelType.MiniMaxH3Image,
        ui_model_type=ModelType.Main,
        title="Model",
    )
    component_source: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="MiniMax-H3-Image diffusers folder (e.g. the components-only install) that supplies the VAE, "
        "tokenizer and processor when the Model is a single-file transformer.",
        input=Input.Direct,
        ui_model_base=BaseModelType.MiniMaxH3Image,
        ui_model_type=ModelType.Main,
        ui_model_format=ModelFormat.Diffusers,
        title="Component Source",
    )
    qwen3_vl_encoder_model: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="Optional single-file Qwen3-VL-32B text encoder (e.g. the truncated int8 repack) used in "
        "place of the encoder a diffusers folder carries. The tokenizer and processor still come from the folder.",
        input=Input.Direct,
        ui_model_base=BaseModelType.MiniMaxH3,
        ui_model_type=ModelType.Qwen3VLEncoder,
        ui_model_format=ModelFormat.Checkpoint,
        title="Qwen3-VL Encoder",
    )

    def invoke(self, context: InvocationContext) -> MiniMaxH3ImageModelLoaderOutput:
        if not context.models.exists(self.model.key):
            raise ValueError(f"Unknown model: {self.model.key}")
        main_config = context.models.get_config(self.model.key)
        if main_config.base is not BaseModelType.MiniMaxH3Image or main_config.type is not ModelType.Main:
            raise ValueError(
                f"Model '{self.model.key}' is not a MiniMax-H3-Image main model (resolved to "
                f"type={getattr(main_config.type, 'value', main_config.type)}, "
                f"base={getattr(main_config.base, 'value', main_config.base)})."
            )
        main_is_folder = main_config.format is ModelFormat.Diffusers
        if main_is_folder and getattr(main_config, "components_only", False):
            raise ValueError(
                f"'{main_config.name}' holds only the shared components (VAE, tokenizer, processor) and has no "
                f"transformer. Select the single-file transformer (starter model '{_TRANSFORMER_STARTER}') as the "
                "Model and this install as its Component Source."
            )

        source_config: Optional[AnyModelConfig] = None
        if self.component_source is not None:
            if not context.models.exists(self.component_source.key):
                raise ValueError(f"Unknown component source: {self.component_source.key}")
            source_config = context.models.get_config(self.component_source.key)
            if not _is_diffusers_main(source_config):
                raise ValueError(
                    f"Component Source '{source_config.name}' must be a MiniMax-H3-Image diffusers folder "
                    f"(resolved to base={getattr(source_config.base, 'value', source_config.base)}, "
                    f"format={getattr(source_config.format, 'value', source_config.format)})."
                )

        transformer = self.model.model_copy(update={"submodel_type": SubModelType.Transformer})

        # VAE, tokenizer and processor: the Model's own folder, else the Component Source.
        if main_is_folder:
            components_from = self.model
        elif self.component_source is not None:
            components_from = self.component_source
        else:
            raise ValueError(
                f"'{main_config.name}' is a single-file transformer with no VAE, tokenizer or processor. Select the "
                f"components install (starter model '{_COMPONENTS_STARTER}') as the Component Source."
            )
        vae = components_from.model_copy(update={"submodel_type": SubModelType.VAE})
        tokenizer = components_from.model_copy(update={"submodel_type": SubModelType.Tokenizer})
        processor = components_from.model_copy(update={"submodel_type": SubModelType.Processor})

        # Text encoder: explicit, else the Model's recorded one, else the Component Source's.
        if self.qwen3_vl_encoder_model is not None:
            if not context.models.exists(self.qwen3_vl_encoder_model.key):
                raise ValueError(f"Unknown text encoder model: {self.qwen3_vl_encoder_model.key}")
            encoder_config = context.models.get_config(self.qwen3_vl_encoder_model.key)
            if (
                encoder_config.base is not BaseModelType.MiniMaxH3
                or encoder_config.type is not ModelType.Qwen3VLEncoder
            ):
                raise ValueError(
                    f"'{encoder_config.name}' is not the MiniMax H3 Qwen3-VL-32B encoder (resolved to "
                    f"type={getattr(encoder_config.type, 'value', encoder_config.type)}, "
                    f"base={getattr(encoder_config.base, 'value', encoder_config.base)}). Starter model "
                    f"'{_ENCODER_STARTER}' provides it."
                )
            text_encoder = self.qwen3_vl_encoder_model.model_copy(update={"submodel_type": SubModelType.TextEncoder})
        elif main_is_folder and _has_submodel(main_config, SubModelType.TextEncoder):
            text_encoder = self.model.model_copy(update={"submodel_type": SubModelType.TextEncoder})
        elif source_config is not None and _has_submodel(source_config, SubModelType.TextEncoder):
            assert self.component_source is not None
            text_encoder = self.component_source.model_copy(update={"submodel_type": SubModelType.TextEncoder})
        else:
            raise ValueError(
                "No Qwen3-VL-32B text encoder is available: the selected install carries none. Select the "
                f"Qwen3-VL Encoder (starter model '{_ENCODER_STARTER}')."
            )

        return MiniMaxH3ImageModelLoaderOutput(
            transformer=TransformerField(transformer=transformer, loras=[]),
            text_encoder=MiniMaxH3TextEncoderField(tokenizer=tokenizer, processor=processor, text_encoder=text_encoder),
            vae=VAEField(vae=vae),
        )
