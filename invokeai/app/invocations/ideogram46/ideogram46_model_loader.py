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
    ModelIdentifierField,
    Qwen3VLEncoderField,
    TransformerField,
    VAEField,
)
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.architectures import accepted_vae_bases, accepts_vae
from invokeai.backend.model_manager.qwen3_vl_labels import raise_for_wrong_qwen3_vl_variant
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
    Qwen3VLVariantType,
    SubModelType,
)


@invocation_output("ideogram46_model_loader_output")
class Ideogram46ModelLoaderOutput(BaseInvocationOutput):
    """Ideogram 4.6 model loader output."""

    transformer: TransformerField = OutputField(description=FieldDescriptions.transformer, title="Transformer")
    qwen3_vl_encoder: Qwen3VLEncoderField = OutputField(
        description=FieldDescriptions.qwen3_vl_encoder, title="Qwen3-VL Encoder"
    )
    vae: VAEField = OutputField(description=FieldDescriptions.vae, title="VAE")


@invocation(
    "ideogram46_model_loader",
    title="Main Model - Ideogram 4.6",
    tags=["model", "ideogram46", "ideogram-4-6"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class Ideogram46ModelLoaderInvocation(BaseInvocation):
    """Loads an Ideogram 4.6 model, outputting its submodels.

    A diffusers pipeline (bf16, nf4 or fp8) bundles the transformer, the Qwen3-VL 8B encoder with its tokenizer and the
    VAE, and needs nothing else selected. A single file (ComfyUI's bf16 or int8_convrot build) is the transformer alone:
    select the Qwen3-VL 8B encoder and the 32-channel VAE here as well.
    """

    model: ModelIdentifierField = InputField(
        description="The Ideogram 4.6 model to load. A diffusers pipeline provides every submodel; a single file is "
        "the transformer alone and needs the components below.",
        input=Input.Direct,
        ui_model_base=BaseModelType.Ideogram46,
        ui_model_type=ModelType.Main,
        title="Model",
    )

    qwen3_vl_encoder_model: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="Standalone Qwen3-VL 8B encoder. Required when Model is a single file; otherwise an override for "
        "the encoder bundled in the diffusers pipeline.",
        input=Input.Direct,
        # Base `any` excludes MiniMax H3's truncated Qwen3-VL-32B, which shares this model type and could otherwise be
        # picked here only to be refused on the way in.
        ui_model_base=BaseModelType.Any,
        ui_model_type=ModelType.Qwen3VLEncoder,
        title="Qwen3-VL Encoder",
    )

    vae_model: Optional[ModelIdentifierField] = InputField(
        default=None,
        description="Standalone VAE (the 32-channel one Ideogram 4.6 shares with FLUX.2). Required when Model is a "
        "single file; otherwise an override for the bundled VAE.",
        input=Input.Direct,
        ui_model_base=accepted_vae_bases(BaseModelType.Ideogram46),
        ui_model_type=ModelType.VAE,
        title="VAE",
    )

    def invoke(self, context: InvocationContext) -> Ideogram46ModelLoaderOutput:
        main_config = context.models.get_config(self.model)
        if main_config.base is not BaseModelType.Ideogram46 or main_config.type is not ModelType.Main:
            raise ValueError(
                f"Model '{main_config.name}' is not an Ideogram 4.6 main model. Select an Ideogram 4.6 transformer."
            )
        is_diffusers = main_config.format is ModelFormat.Diffusers

        if self.qwen3_vl_encoder_model is not None:
            encoder_config = context.models.get_config(self.qwen3_vl_encoder_model)
            if encoder_config.type is not ModelType.Qwen3VLEncoder:
                raise ValueError(f"'{encoder_config.name}' is not a Qwen3-VL encoder.")
            # The 4B encoder installs under the same type and would produce 33280 features instead of 53248.
            raise_for_wrong_qwen3_vl_variant(
                encoder_config.name,
                getattr(encoder_config, "variant", None),
                Qwen3VLVariantType.Qwen3VL_8B,
                "Ideogram 4.6",
            )
            tokenizer = self.qwen3_vl_encoder_model.model_copy(update={"submodel_type": SubModelType.Tokenizer})
            text_encoder = self.qwen3_vl_encoder_model.model_copy(update={"submodel_type": SubModelType.TextEncoder})
        elif is_diffusers:
            tokenizer = self.model.model_copy(update={"submodel_type": SubModelType.Tokenizer})
            text_encoder = self.model.model_copy(update={"submodel_type": SubModelType.TextEncoder})
        else:
            raise ValueError(
                "A single-file Ideogram 4.6 transformer carries no text encoder. Select the standalone Qwen3-VL 8B "
                "encoder on this node, or use the diffusers pipeline, which bundles one."
            )

        if self.vae_model is not None:
            vae_config = context.models.get_config(self.vae_model)
            if vae_config.type is not ModelType.VAE or not accepts_vae(
                BaseModelType.Ideogram46, vae_config.base, getattr(vae_config, "latent_channels", None)
            ):
                accepted = " or ".join(base.value for base in accepted_vae_bases(BaseModelType.Ideogram46))
                raise ValueError(
                    f"VAE '{vae_config.name}' is not compatible with Ideogram 4.6. Select a VAE of base {accepted}."
                )
            vae = self.vae_model.model_copy(update={"submodel_type": SubModelType.VAE})
        elif is_diffusers:
            vae = self.model.model_copy(update={"submodel_type": SubModelType.VAE})
        else:
            raise ValueError(
                "A single-file Ideogram 4.6 transformer carries no VAE. Select the standalone 32-channel VAE on this "
                "node, or use the diffusers pipeline, which bundles one."
            )

        return Ideogram46ModelLoaderOutput(
            transformer=TransformerField(
                transformer=self.model.model_copy(update={"submodel_type": SubModelType.Transformer}), loras=[]
            ),
            qwen3_vl_encoder=Qwen3VLEncoderField(tokenizer=tokenizer, text_encoder=text_encoder, loras=[]),
            vae=VAEField(vae=vae),
        )
