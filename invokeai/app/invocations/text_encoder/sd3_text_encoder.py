from typing import Tuple

import torch
from transformers import (
    CLIPTextModel,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
    T5EncoderModel,
    T5Tokenizer,
)

from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    Input,
    InputField,
    SD3ConditioningField,
)
from invokeai.app.invocations.metadata import extract_encoder_model, extract_loras_metadata
from invokeai.app.invocations.model import CLIPField, LoRAField, T5EncoderField
from invokeai.app.invocations.primitives import SD3ConditioningOutput
from invokeai.app.invocations.text_encoder.encoder_loras import iter_encoder_loras
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.patches.lora_conversions.sd3_lora_constants import SD3_LORA_CLIP_G_PREFIX, SD3_LORA_CLIP_L_PREFIX
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData, SD3ConditioningInfo
from invokeai.backend.text_encoder import EncoderLoras, text_encoder_on_device

# The SD3 T5 Max Sequence Length set based on the default in diffusers.
SD3_T5_MAX_SEQ_LEN = 256


@invocation(
    "sd3_text_encoder",
    title="Prompt - SD3",
    tags=["prompt", "conditioning", "sd3"],
    category="prompt",
    version="1.1.0",
    idle_gpu_offloadable=True,
)
class Sd3TextEncoderInvocation(BaseInvocation):
    """Encodes and preps a prompt for a SD3 image."""

    clip_l: CLIPField = InputField(
        title="CLIP L",
        description=FieldDescriptions.clip,
        input=Input.Connection,
    )
    clip_g: CLIPField = InputField(
        title="CLIP G",
        description=FieldDescriptions.clip,
        input=Input.Connection,
    )

    # The SD3 models were trained with text encoder dropout, so the T5 encoder can be omitted to save time/memory.
    t5_encoder: T5EncoderField | None = InputField(
        title="T5Encoder",
        default=None,
        description=FieldDescriptions.t5_encoder,
        input=Input.Connection,
    )
    prompt: str = InputField(description="Text prompt to encode.")

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> SD3ConditioningOutput:
        # Note: The text encoding model are run in separate functions to ensure that all model references are locally
        # scoped. This ensures that earlier models can be freed and gc'd before loading later models (if necessary).

        applied_loras: list[LoRAField] = []
        clip_l_embeddings, clip_l_pooled_embeddings = self._clip_encode(
            context, self.clip_l, SD3_LORA_CLIP_L_PREFIX, applied_loras
        )
        clip_g_embeddings, clip_g_pooled_embeddings = self._clip_encode(
            context, self.clip_g, SD3_LORA_CLIP_G_PREFIX, applied_loras
        )

        t5_embeddings: torch.Tensor | None = None
        if self.t5_encoder is not None:
            t5_embeddings = self._t5_encode(context, SD3_T5_MAX_SEQ_LEN)

        # Move all embeddings to CPU for storage to save VRAM
        # They will be moved to the appropriate device when used by the denoiser
        clip_l_embeddings = clip_l_embeddings.detach().to("cpu")
        clip_l_pooled_embeddings = clip_l_pooled_embeddings.detach().to("cpu")
        clip_g_embeddings = clip_g_embeddings.detach().to("cpu")
        clip_g_pooled_embeddings = clip_g_pooled_embeddings.detach().to("cpu")
        if t5_embeddings is not None:
            t5_embeddings = t5_embeddings.detach().to("cpu")

        conditioning_data = ConditioningFieldData(
            conditionings=[
                SD3ConditioningInfo(
                    clip_l_embeds=clip_l_embeddings,
                    clip_l_pooled_embeds=clip_l_pooled_embeddings,
                    clip_g_embeds=clip_g_embeddings,
                    clip_g_pooled_embeds=clip_g_pooled_embeddings,
                    t5_embeds=t5_embeddings,
                )
            ]
        )

        conditioning_name = context.conditioning.save(conditioning_data)
        loras = extract_loras_metadata(applied_loras, target="text_encoder")
        return SD3ConditioningOutput(
            conditioning=SD3ConditioningField(
                conditioning_name=conditioning_name,
                prompt=self.prompt,
                t5_encoder=extract_encoder_model(self.t5_encoder),
                clip_l_model=extract_encoder_model(self.clip_l),
                clip_g_model=extract_encoder_model(self.clip_g),
                loras=loras,
            )
        )

    def _t5_encode(self, context: InvocationContext, max_seq_len: int) -> torch.Tensor:
        assert self.t5_encoder is not None
        prompt = [self.prompt]

        t5_text_encoder_info = context.models.load(self.t5_encoder.text_encoder)
        t5_tokenizer_info = context.models.load(self.t5_encoder.tokenizer)
        t5_tokenizer = t5_tokenizer_info.model
        with text_encoder_on_device(t5_text_encoder_info) as encoder:
            context.util.signal_progress("Running T5 encoder")
            t5_text_encoder, t5_device = encoder.model, encoder.device
            assert isinstance(t5_text_encoder, T5EncoderModel)
            assert isinstance(t5_tokenizer, T5Tokenizer)

            text_inputs = t5_tokenizer(
                prompt,
                padding="max_length",
                max_length=max_seq_len,
                truncation=True,
                add_special_tokens=True,
                return_tensors="pt",
            )
            text_input_ids = text_inputs.input_ids
            untruncated_ids = t5_tokenizer(prompt, padding="longest", return_tensors="pt").input_ids
            assert isinstance(text_input_ids, torch.Tensor)
            assert isinstance(untruncated_ids, torch.Tensor)
            if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
                text_input_ids, untruncated_ids
            ):
                removed_text = t5_tokenizer.batch_decode(untruncated_ids[:, max_seq_len - 1 : -1])
                context.logger.warning(
                    "The following part of your input was truncated because `max_sequence_length` is set to "
                    f" {max_seq_len} tokens: {removed_text}"
                )

            prompt_embeds = t5_text_encoder(text_input_ids.to(t5_device))[0]

        assert isinstance(prompt_embeds, torch.Tensor)
        return prompt_embeds

    def _clip_encode(
        self,
        context: InvocationContext,
        clip_model: CLIPField,
        lora_prefix: str,
        applied_loras: list[LoRAField],
        tokenizer_max_length: int = 77,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode with one CLIP encoder. `lora_prefix` picks that encoder's layers out of an SD 3 LoRA, which keeps
        CLIP-L and CLIP-G apart: both name their modules `text_model.encoder.layers.N...`."""
        prompt = [self.prompt]

        clip_text_encoder_info = context.models.load(clip_model.text_encoder)
        clip_tokenizer_info = context.models.load(clip_model.tokenizer)
        clip_tokenizer = clip_tokenizer_info.model
        loras = EncoderLoras(iter_encoder_loras(context, clip_model.loras), lora_prefix)
        with text_encoder_on_device(clip_text_encoder_info, loras=loras) as encoder:
            applied_loras.extend(encoder.applied_loras)
            context.util.signal_progress("Running CLIP encoder")
            clip_text_encoder, clip_device = encoder.model, encoder.device
            assert isinstance(clip_text_encoder, (CLIPTextModel, CLIPTextModelWithProjection))
            assert isinstance(clip_tokenizer, CLIPTokenizer)

            clip_text_encoder = clip_text_encoder.eval().requires_grad_(False)

            text_inputs = clip_tokenizer(
                prompt,
                padding="max_length",
                max_length=tokenizer_max_length,
                truncation=True,
                return_tensors="pt",
            )

            text_input_ids = text_inputs.input_ids
            untruncated_ids = clip_tokenizer(prompt, padding="longest", return_tensors="pt").input_ids
            assert isinstance(text_input_ids, torch.Tensor)
            assert isinstance(untruncated_ids, torch.Tensor)
            if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
                text_input_ids, untruncated_ids
            ):
                removed_text = clip_tokenizer.batch_decode(untruncated_ids[:, tokenizer_max_length - 1 : -1])
                context.logger.warning(
                    "The following part of your input was truncated because CLIP can only handle sequences up to"
                    f" {tokenizer_max_length} tokens: {removed_text}"
                )
            prompt_embeds = clip_text_encoder(input_ids=text_input_ids.to(clip_device), output_hidden_states=True)
            # SD 3 conditions on the projected pooled output. A separately installed CLIP-L is a plain CLIPTextModel,
            # whose unprojected pooled output is the same value: SD 3's CLIP-L projection is the identity.
            if isinstance(clip_text_encoder, CLIPTextModelWithProjection):
                pooled_prompt_embeds = prompt_embeds.text_embeds
            else:
                pooled_prompt_embeds = prompt_embeds.pooler_output
            prompt_embeds = prompt_embeds.hidden_states[-2]

            return prompt_embeds, pooled_prompt_embeds
