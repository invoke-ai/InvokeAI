from contextlib import ExitStack

import torch

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import FieldDescriptions, Input, InputField, UIComponent
from invokeai.app.invocations.model import Qwen3VLEncoderField
from invokeai.app.invocations.primitives import Ideogram46ConditioningOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.ideogram46.text_encoding import encode_ideogram46_prompt
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    Ideogram46ConditioningInfo,
)
from invokeai.backend.util.devices import TorchDevice


@invocation(
    "ideogram46_text_encoder",
    title="Prompt - Ideogram 4.6",
    tags=["prompt", "conditioning", "ideogram46", "ideogram-4-6"],
    category="conditioning",
    version="1.0.0",
    classification=Classification.Prototype,
    idle_gpu_offloadable=True,
)
class Ideogram46TextEncoderInvocation(BaseInvocation):
    """Encodes a prompt for Ideogram 4.6 using the Qwen3-VL 8B encoder.

    The same node encodes the negative prompt (only used above guidance 1) with `with_reference_images` off.
    """

    prompt: str = InputField(description="The prompt to encode.", ui_component=UIComponent.Textarea)
    with_reference_images: bool = InputField(
        default=False,
        description="Whether the denoise node is given reference images. The prompt is templated differently for an "
        "edit: the assistant turn is left unopened, and the denoise node refuses conditioning built for the other case.",
    )
    qwen3_vl_encoder: Qwen3VLEncoderField = InputField(
        title="Qwen3-VL Encoder",
        description=FieldDescriptions.qwen3_vl_encoder,
        input=Input.Connection,
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> Ideogram46ConditioningOutput:
        text_encoder_info = context.models.load(self.qwen3_vl_encoder.text_encoder)
        tokenizer_info = context.models.load(self.qwen3_vl_encoder.tokenizer)

        # A GGUF build dequantizes each Linear per forward, a transient its resident size does not cover; zero for
        # other builds.
        dequant_bytes = peak_dequant_transient_bytes(
            text_encoder_info.model, TorchDevice.choose_bfloat16_safe_dtype(text_encoder_info.compute_device)
        )
        with ExitStack() as exit_stack:
            (_, text_encoder) = exit_stack.enter_context(
                text_encoder_info.model_on_device(working_mem_bytes=dequant_bytes)
            )
            (_, tokenizer) = exit_stack.enter_context(tokenizer_info.model_on_device())

            context.util.signal_progress("Running Qwen3-VL text encoder")
            prompt_embeds = encode_ideogram46_prompt(
                self.prompt,
                tokenizer,
                text_encoder,
                with_reference_images=self.with_reference_images,
                device=text_encoder_info.compute_device,
            )

        conditioning_data = ConditioningFieldData(
            conditionings=[
                Ideogram46ConditioningInfo(
                    prompt_embeds=prompt_embeds.detach().to("cpu"), with_reference_images=self.with_reference_images
                )
            ]
        )
        return Ideogram46ConditioningOutput.build(context.conditioning.save(conditioning_data))
