from contextlib import ExitStack

import torch
from transformers import PreTrainedTokenizerBase

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import FieldDescriptions, ImageField, Input, InputField, UIComponent
from invokeai.app.invocations.model import Qwen35EncoderField
from invokeai.app.invocations.primitives import MossImageConditioningOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, Qwen35VariantType, SubModelType
from invokeai.backend.moss_image.text_encoding import (
    MOSS_MAX_REFERENCE_IMAGES,
    encode_moss_prompt,
    encode_moss_prompt_with_images,
    prepare_moss_vlm_reference,
    tokenize_moss_prompt_with_images,
    working_memory_bytes,
)
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    MossImageConditioningInfo,
)
from invokeai.backend.util.devices import TorchDevice


@invocation(
    "moss_image_text_encoder",
    title="Prompt - MOSS-Image",
    tags=["prompt", "conditioning", "moss_image", "moss-image"],
    category="conditioning",
    version="1.1.0",
    classification=Classification.Prototype,
    idle_gpu_offloadable=True,
)
class MossImageTextEncoderInvocation(BaseInvocation):
    """Encodes a prompt for MOSS-Image with its Qwen3.5-9B text encoder.

    The prompt is the user turn of a chat, read after the encoder's final norm, as the reference pipeline encodes it.
    Natural language, tag sequences and MOSS layout JSON all go in as they are.

    Reference images condition an ai-toolkit MOSS-Image edit LoRA (see the MOSS-Image Edit LoRA node): Qwen3.5's
    vision tower reads them ahead of the prompt, as the LoRA was trained. Give the negative prompt the same images.
    The prompt is also encoded without them, for the steps the edit LoRA is not active on.
    """

    prompt: str = InputField(description="Text prompt to encode.", ui_component=UIComponent.Textarea)
    qwen3_5_encoder: Qwen35EncoderField = InputField(
        title="Qwen3.5 Encoder",
        description=FieldDescriptions.qwen3_5_encoder,
        input=Input.Connection,
    )
    reference_images: list[ImageField] = InputField(
        default=[],
        max_length=MOSS_MAX_REFERENCE_IMAGES,
        description="Up to three reference images for an edit LoRA, read by Qwen3.5's vision tower in this order "
        "(Picture 1, 2, 3). Give the negative prompt the same images, in the same order.",
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> MossImageConditioningOutput:
        prompt_embeds, text_only_embeds = self._encode(context)
        # Detached and on the CPU: this node may run on a borrowed idle GPU, released as soon as it returns.
        info = MossImageConditioningInfo(
            prompt_embeds=prompt_embeds.detach().to("cpu"),
            num_reference_images=len(self.reference_images),
            text_only_embeds=None if text_only_embeds is None else text_only_embeds.detach().to("cpu"),
        )
        conditioning_data = ConditioningFieldData(conditionings=[info])
        conditioning_name = context.conditioning.save(conditioning_data)
        return MossImageConditioningOutput.build(conditioning_name)

    def _encode(self, context: InvocationContext) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The prompt's embeddings, and with reference images also the prompt's alone."""
        # Imported here: transformers' qwen3_5 modeling module costs ~0.25 s, which every app start would otherwise
        # pay through this node module.
        from invokeai.backend.qwen3_5.qwen3_5_encoder import Qwen35Encoder

        self._raise_unless_qwen3_5_9b(context)
        images = [
            prepare_moss_vlm_reference(context.images.get_pil(field.image_name)) for field in self.reference_images
        ]
        tokenizer_info = context.models.load(self.qwen3_5_encoder.tokenizer)
        image_inputs = vision_info = None
        if images:
            # On the CPU, before either tower is read: a reference the image processor refuses fails here.
            with tokenizer_info as tokenizer:
                image_inputs = tokenize_moss_prompt_with_images(self.prompt, images, tokenizer)
            # Before the encoder, so an encoder file without a vision tower is refused ahead of reading the far
            # larger language model. The tower is its own cache entry: text-only prompts never load it.
            vision_info = context.models.load(
                self.qwen3_5_encoder.text_encoder.model_copy(update={"submodel_type": SubModelType.VisionEncoder})
            )
        encoder_info = context.models.load(self.qwen3_5_encoder.text_encoder)
        if vision_info is not None and vision_info.compute_device != encoder_info.compute_device:
            raise RuntimeError(
                f"The vision tower runs on {vision_info.compute_device} and the encoder on "
                f"{encoder_info.compute_device}; a prompt with reference images needs both on one device. "
                "Give both the same CPU Only setting in the Model Manager."
            )
        # A quantized build dequantizes each packed Linear per forward, a transient its resident size does not cover.
        # Read from the unlocked model, before the lock the reservation applies to; zero for a dense build.
        working_mem_bytes = peak_dequant_transient_bytes(
            encoder_info.model, TorchDevice.choose_bfloat16_safe_dtype(encoder_info.compute_device)
        )
        if image_inputs is not None:
            # The image path does not truncate: this is the prompt's natural length.
            working_mem_bytes += working_memory_bytes(image_inputs.input_ids.shape[1])

        context.util.signal_progress("Running Qwen3.5 text encoder")
        with ExitStack() as exit_stack:
            (_, encoder) = exit_stack.enter_context(encoder_info.model_on_device(working_mem_bytes=working_mem_bytes))
            if not isinstance(encoder, Qwen35Encoder):
                raise TypeError(f"Expected a Qwen3.5 encoder, got {type(encoder).__name__}.")
            # The compute device, not where the weights sit: partial loading may have left them all in RAM.
            device = encoder_info.compute_device
            (_, tokenizer) = exit_stack.enter_context(tokenizer_info.model_on_device())
            if not isinstance(tokenizer, PreTrainedTokenizerBase):
                raise TypeError(f"Expected a tokenizer, got {type(tokenizer).__name__}.")
            text_only = encode_moss_prompt(self.prompt, tokenizer, encoder, device=device)
            if image_inputs is None:
                return text_only, None
            assert vision_info is not None
            # Locked after the encoder, with its reservation: the cache counts the locked encoder as in use, so
            # the tower takes only VRAM beyond the room the encoder's forward needs.
            (_, vision_tower) = exit_stack.enter_context(
                vision_info.model_on_device(working_mem_bytes=working_mem_bytes)
            )
            return encode_moss_prompt_with_images(image_inputs, encoder, vision_tower, device=device), text_only

    def _raise_unless_qwen3_5_9b(self, context: InvocationContext) -> None:
        """Refuse any encoder but the 9B, from its record, before its weights are loaded.

        The model loader checks this, but a workflow can wire this node to another loader's encoder output -- Anima's
        Qwen3.5 4B, say. That one loads (~8 GB) and then fails without its final norm, or later on a 2560-against-4096
        shape, neither of which names the encoder the user picked.
        """
        config = context.models.get_config(self.qwen3_5_encoder.text_encoder)
        from_moss_pipeline = config.type is ModelType.Main and config.base is BaseModelType.MossImage
        is_9b = (
            config.type is ModelType.Qwen35Encoder and getattr(config, "variant", None) == Qwen35VariantType.Qwen35_9B
        )
        if not (from_moss_pipeline or is_9b):
            raise ValueError(
                f"'{config.name}' is not a Qwen3.5 9B encoder, which MOSS-Image conditions on (hidden size 4096). "
                "Select a Qwen3.5 9B encoder, or the MOSS-Image diffusers model's own, on the MOSS-Image model loader."
            )
