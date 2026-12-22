import torch

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    ImageField,
    Input,
    InputField,
    MiniMaxH3ImageConditioningField,
    UIComponent,
)
from invokeai.app.invocations.metadata import extract_standalone_encoder_and_source
from invokeai.app.invocations.model import MiniMaxH3TextEncoderField
from invokeai.app.invocations.primitives import MiniMaxH3ImageConditioningOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.minimax_h3.text_conditioning import estimate_conditioner_working_memory
from invokeai.backend.minimax_h3_image.constants import MAX_REFERENCES
from invokeai.backend.minimax_h3_image.references import prepare_references
from invokeai.backend.minimax_h3_image.text_conditioning import build_request_presentation, encode_presentation
from invokeai.backend.model_manager.load.model_cache.utils import get_effective_device
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    MiniMaxH3ImageConditioningInfo,
)
from invokeai.backend.util.devices import TorchDevice


@invocation(
    "minimax_h3_image_text_encoder",
    title="Prompt - MiniMax-H3-Image",
    tags=["prompt", "conditioning", "minimax", "image"],
    category="conditioning",
    version="1.1.0",
    classification=Classification.Prototype,
    idle_gpu_offloadable=True,
)
class MiniMaxH3ImageTextEncoderInvocation(BaseInvocation):
    """Encodes a prompt, and optional reference images for an edit, for MiniMax-H3-Image.

    The conditioning is Qwen3-VL-32B's *unnormalized* layer-50 hidden state. H3-Image is guidance-distilled: there
    is no negative prompt. Each reference image is presented to the encoder's vision tower after a "Picture i: "
    label, in the order given, and the Denoise node VAE-encodes the same images, so the conditioning records
    their names. Reference images are read upright and in RGB.
    """

    prompt: str = InputField(description="Text prompt for MiniMax-H3-Image.", ui_component=UIComponent.Textarea)
    text_encoder: MiniMaxH3TextEncoderField = InputField(
        title="Qwen3-VL Encoder",
        description=FieldDescriptions.minimax_h3_text_encoder,
        input=Input.Connection,
    )
    reference_images: list[ImageField] | None = InputField(
        default=None,
        description=f"Reference images for an edit, in the order they are labelled in the prompt (at most "
        f"{MAX_REFERENCES}).",
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> MiniMaxH3ImageConditioningOutput:
        references = self.reference_images or []
        if len(references) > MAX_REFERENCES:
            raise ValueError(
                f"MiniMax-H3-Image takes at most {MAX_REFERENCES} reference images, got {len(references)}."
            )
        # Decode and resize before the text encoder loads, so a bad image fails before the 32B model does.
        prepared = prepare_references([context.images.get_pil(image.image_name) for image in references])

        # Load the largest model first: loading the text encoder evicts unlocked small entries from the RAM cache, so
        # a tokenizer/processor loaded before it would be dropped and re-read ("model loading order is
        # non-optimal", issue #7513).
        text_encoder_info = context.models.load(self.text_encoder.text_encoder)
        tokenizer_info = context.models.load(self.text_encoder.tokenizer)
        processor_info = context.models.load(self.text_encoder.processor)
        with tokenizer_info.model_on_device() as (_, tokenizer), processor_info.model_on_device() as (_, processor):
            presentation = build_request_presentation(
                tokenizer, processor, self.prompt, [reference.vision_image for reference in prepared]
            )
            # An nvfp4 or GGUF build dequantizes each packed Linear per forward, a transient its resident size does
            # not cover; read from the unlocked model, before the lock the reservation applies to. The conditioner's
            # activations grow with the sequence and the vision patches, so the cache must leave room for them.
            working_mem_bytes = peak_dequant_transient_bytes(
                text_encoder_info.model, TorchDevice.choose_bfloat16_safe_dtype(text_encoder_info.compute_device)
            ) + estimate_conditioner_working_memory(len(presentation.token_ids), presentation.num_vision_patches)
            with text_encoder_info.model_on_device(working_mem_bytes=working_mem_bytes) as (_, text_encoder):
                device = get_effective_device(text_encoder)
                context.util.signal_progress("Running Qwen3-VL text encoder")
                prompt_embeds, text_token_tags = encode_presentation(text_encoder, processor, presentation, device)

        # Persist on CPU; required by the idle-GPU-offload contract of this node.
        conditioning_data = ConditioningFieldData(
            conditionings=[
                MiniMaxH3ImageConditioningInfo(
                    prompt_embeds=prompt_embeds.detach().to("cpu"),
                    text_token_tags=text_token_tags.detach().to("cpu"),
                    reference_image_names=tuple(image.image_name for image in references),
                )
            ]
        )
        conditioning_name = context.conditioning.save(conditioning_data)
        encoder_model, component_source = extract_standalone_encoder_and_source(self.text_encoder)
        return MiniMaxH3ImageConditioningOutput(
            conditioning=MiniMaxH3ImageConditioningField(
                conditioning_name=conditioning_name,
                prompt=self.prompt,
                minimax_h3_text_encoder_model=encoder_model,
                minimax_h3_image_component_source=component_source,
            )
        )
