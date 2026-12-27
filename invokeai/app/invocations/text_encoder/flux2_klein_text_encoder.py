"""Flux2 Klein Text Encoder Invocation.

Flux2 Klein uses Qwen3 as the text encoder instead of CLIP+T5.
The key difference is that it extracts hidden states from layers (9, 18, 27)
and stacks them together for richer text representations.

This implementation matches the diffusers Flux2KleinPipeline exactly.
"""

from contextlib import ExitStack
from typing import Literal, Optional, Tuple

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from invokeai.app.invocations.baseinvocation import BaseInvocation, Classification, invocation
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    FluxConditioningField,
    Input,
    InputField,
    TensorField,
    UIComponent,
)
from invokeai.app.invocations.metadata import extract_loras_metadata, extract_standalone_encoder_and_source
from invokeai.app.invocations.model import LoRAField, Qwen3EncoderField
from invokeai.app.invocations.primitives import FluxConditioningOutput
from invokeai.app.invocations.text_encoder.encoder_loras import iter_encoder_loras
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.patches.lora_conversions.flux_lora_constants import FLUX_LORA_T5_PREFIX
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData, FLUXConditioningInfo
from invokeai.backend.text_encoder import EncoderLoras, text_encoder_on_device
from invokeai.backend.util.devices import TorchDevice

# FLUX.2 Klein extracts hidden states from these specific layers
# Matching diffusers Flux2KleinPipeline: (9, 18, 27)
# hidden_states[0] is embedding layer, so layer N is at index N
KLEIN_EXTRACTION_LAYERS = (9, 18, 27)

# Default max sequence length for Klein models
KLEIN_MAX_SEQ_LEN = 512


@invocation(
    "flux2_klein_text_encoder",
    title="Prompt - Flux2 Klein",
    tags=["prompt", "conditioning", "flux", "klein", "qwen3"],
    category="prompt",
    version="1.2.0",
    classification=Classification.Prototype,
    idle_gpu_offloadable=True,
)
class Flux2KleinTextEncoderInvocation(BaseInvocation):
    """Encodes and preps a prompt for Flux2 Klein image generation.

    Flux2 Klein uses Qwen3 as the text encoder, extracting hidden states from
    layers (9, 18, 27) and stacking them for richer text representations.
    This matches the diffusers Flux2KleinPipeline implementation exactly.
    """

    prompt: str = InputField(description="Text prompt to encode.", ui_component=UIComponent.Textarea)
    qwen3_encoder: Qwen3EncoderField = InputField(
        title="Qwen3 Encoder",
        description=FieldDescriptions.qwen3_encoder,
        input=Input.Connection,
    )
    max_seq_len: Literal[256, 512] = InputField(
        default=512,
        description="Max sequence length for the Qwen3 encoder.",
    )
    mask: Optional[TensorField] = InputField(
        default=None,
        description="A mask defining the region that this conditioning prompt applies to.",
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> FluxConditioningOutput:
        # Open the exitstack here to lock models for the duration of the node
        applied_loras: list[LoRAField] = []
        with ExitStack() as exit_stack:
            # Pass the locked stack down to the helper function
            qwen3_embeds, pooled_embeds = self._encode_prompt(context, exit_stack, applied_loras)

            # Save the conditioning CPU-backed: this node is idle_gpu_offloadable, so the
            # encode may have run on a BORROWED GPU whose pool lock is released the moment
            # this node returns — tensors left on it would pin VRAM on a device another
            # session may immediately start using. Mirrors flux_text_encoder / flux_redux.
            qwen3_embeds = qwen3_embeds.detach().to("cpu")
            pooled_embeds = pooled_embeds.detach().to("cpu")

            conditioning_data = ConditioningFieldData(
                conditionings=[FLUXConditioningInfo(clip_embeds=pooled_embeds, t5_embeds=qwen3_embeds)]
            )

            # The models are still locked while we save the data
            conditioning_name = context.conditioning.save(conditioning_data)
            loras = extract_loras_metadata(applied_loras, target="text_encoder")
            qwen3_encoder_model, qwen3_source = extract_standalone_encoder_and_source(self.qwen3_encoder)
            return FluxConditioningOutput(
                conditioning=FluxConditioningField(
                    conditioning_name=conditioning_name,
                    mask=self.mask,
                    prompt=self.prompt,
                    qwen3_encoder=qwen3_encoder_model,
                    qwen3_source=qwen3_source,
                    loras=loras,
                )
            )

    def _encode_prompt(
        self, context: InvocationContext, exit_stack: ExitStack, applied_loras: list[LoRAField]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prompt = self.prompt

        text_encoder_info = context.models.load(self.qwen3_encoder.text_encoder)
        tokenizer_info = context.models.load(self.qwen3_encoder.tokenizer)
        tokenizer = tokenizer_info.model
        loras = EncoderLoras(
            iter_encoder_loras(context, self.qwen3_encoder.loras),
            FLUX_LORA_T5_PREFIX,
            # The pipeline loader fixes bfloat16; patch weights stay in what the device supports.
            dtype=TorchDevice.choose_bfloat16_safe_dtype(text_encoder_info.compute_device),
        )
        encoder = exit_stack.enter_context(text_encoder_on_device(text_encoder_info, loras=loras))
        applied_loras.extend(encoder.applied_loras)
        text_encoder, device = encoder.model, encoder.device

        context.util.signal_progress("Running Qwen3 text encoder (Klein)")

        if not isinstance(text_encoder, PreTrainedModel):
            raise TypeError(
                f"Expected PreTrainedModel for text encoder, got {type(text_encoder).__name__}. "
                "The Qwen3 encoder model may be corrupted or incompatible."
            )
        if not isinstance(tokenizer, PreTrainedTokenizerBase):
            raise TypeError(
                f"Expected PreTrainedTokenizerBase for tokenizer, got {type(tokenizer).__name__}. "
                "The Qwen3 tokenizer may be corrupted or incompatible."
            )

        messages = [{"role": "user", "content": prompt}]

        text: str = tokenizer.apply_chat_template(  # type: ignore[assignment]
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_len,
        )

        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        # Forward pass through the model
        outputs = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        if not hasattr(outputs, "hidden_states") or outputs.hidden_states is None:
            raise RuntimeError(
                "Text encoder did not return hidden_states. "
                "Ensure output_hidden_states=True is supported by this model."
            )
        num_hidden_layers = len(outputs.hidden_states)

        hidden_states_list = []
        for layer_idx in KLEIN_EXTRACTION_LAYERS:
            if layer_idx >= num_hidden_layers:
                layer_idx = num_hidden_layers - 1
            hidden_states_list.append(outputs.hidden_states[layer_idx])

        out = torch.stack(hidden_states_list, dim=1)
        out = out.to(dtype=text_encoder.dtype, device=device)

        batch_size, num_channels, seq_len, hidden_dim = out.shape
        prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)

        last_hidden_state = outputs.hidden_states[-1]
        expanded_mask = attention_mask.unsqueeze(-1).expand_as(last_hidden_state).float()
        sum_embeds = (last_hidden_state * expanded_mask).sum(dim=1)
        num_tokens = expanded_mask.sum(dim=1).clamp(min=1)
        pooled_embeds = sum_embeds / num_tokens

        return prompt_embeds, pooled_embeds
