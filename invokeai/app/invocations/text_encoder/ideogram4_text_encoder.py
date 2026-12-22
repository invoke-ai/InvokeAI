import json
from contextlib import ExitStack

import torch

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    Ideogram4ConditioningField,
    Input,
    InputField,
    UIComponent,
)
from invokeai.app.invocations.metadata import extract_encoder_model
from invokeai.app.invocations.model import Qwen3EncoderField
from invokeai.app.invocations.primitives import Ideogram4ConditioningOutput
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.ideogram4.text_encoding import encode_qwen3vl_prompt
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    Ideogram4ConditioningInfo,
)
from invokeai.backend.util.devices import TorchDevice


@invocation(
    "ideogram4_text_encoder",
    title="Prompt - Ideogram 4",
    tags=["prompt", "conditioning", "ideogram4"],
    category="conditioning",
    version="1.1.0",
    classification=Classification.Prototype,
    idle_gpu_offloadable=True,
)
class Ideogram4TextEncoderInvocation(BaseInvocation):
    """Encodes a prompt for Ideogram 4 using the Qwen3-VL encoder.

    The prompt is normally a structured JSON caption (see the Ideogram 4 prompting guide);
    plain text also works but yields lower-quality results.
    """

    prompt: str = InputField(
        description="The prompt to encode. A structured JSON caption is recommended.",
        ui_component=UIComponent.Textarea,
    )
    qwen3_encoder: Qwen3EncoderField = InputField(
        title="Qwen3-VL Encoder",
        description=FieldDescriptions.qwen3_encoder,
        input=Input.Connection,
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> Ideogram4ConditioningOutput:
        text_encoder_info = context.models.load(self.qwen3_encoder.text_encoder)
        tokenizer_info = context.models.load(self.qwen3_encoder.tokenizer)

        # A GGUF build dequantizes each Linear per forward, a transient its resident size does not cover;
        # zero for other builds.
        dequant_bytes = peak_dequant_transient_bytes(
            text_encoder_info.model, TorchDevice.choose_bfloat16_safe_dtype(text_encoder_info.compute_device)
        )
        with ExitStack() as exit_stack:
            (_, text_encoder) = exit_stack.enter_context(
                text_encoder_info.model_on_device(working_mem_bytes=dequant_bytes)
            )
            (_, tokenizer) = exit_stack.enter_context(tokenizer_info.model_on_device())

            context.util.signal_progress("Running Qwen3-VL text encoder")
            prompt_embeds = encode_qwen3vl_prompt(
                self.prompt, tokenizer, text_encoder, device=text_encoder_info.compute_device
            )

        # Move to CPU for storage to save VRAM.
        prompt_embeds = prompt_embeds.detach().to("cpu")
        conditioning_data = ConditioningFieldData(
            conditionings=[Ideogram4ConditioningInfo(prompt_embeds=prompt_embeds)]
        )
        conditioning_name = context.conditioning.save(conditioning_data)
        typed_prompt, ideogram4_caption, color_palette = self._extract_caption(self.prompt)
        return Ideogram4ConditioningOutput(
            conditioning=Ideogram4ConditioningField(
                conditioning_name=conditioning_name,
                prompt=typed_prompt,
                ideogram4_caption=ideogram4_caption,
                color_palette=color_palette,
                qwen3_vl_encoder=extract_encoder_model(self.qwen3_encoder),
            )
        )

    @staticmethod
    def _extract_caption(prompt: str) -> tuple[str, str | None, list[str] | None]:
        trimmed = prompt.strip()
        if not trimmed.startswith("{"):
            return prompt, None, None
        try:
            parsed = json.loads(trimmed)
        except ValueError:
            return prompt, None, None
        if isinstance(parsed, dict) and "high_level_description" in parsed and "compositional_deconstruction" in parsed:
            raw_desc = parsed.get("high_level_description")
            typed_prompt = raw_desc if isinstance(raw_desc, str) else prompt
            style_desc = parsed.get("style_description")
            raw_palette = style_desc.get("color_palette") if isinstance(style_desc, dict) else None
            palette = (
                [c for c in raw_palette if isinstance(c, str)]
                if isinstance(raw_palette, list) and all(isinstance(c, str) for c in raw_palette) and raw_palette
                else None
            )
            return typed_prompt, prompt, palette
        return prompt, None, None
