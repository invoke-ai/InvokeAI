from contextlib import ExitStack
from typing import Iterator, Tuple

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
from invokeai.app.invocations.model import CLIPField, T5EncoderField
from invokeai.app.invocations.primitives import SD3ConditioningOutput
from invokeai.app.invocations.text_encoder.lora_tracking import (
    record_candidate_lora,
    track_applied_loras,
    track_patch_candidates,
)
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.taxonomy import ModelFormat
from invokeai.backend.patches.layer_patcher import LayerPatcher, PatchSpec
from invokeai.backend.patches.lora_conversions.sd3_lora_constants import SD3_LORA_CLIP_G_PREFIX, SD3_LORA_CLIP_L_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.dequantizing_linear import peak_dequant_transient_bytes
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData, SD3ConditioningInfo
from invokeai.backend.t5.t5_encoder import t5_dtype_for_device
from invokeai.backend.util.fp8 import peak_fp8_cast_transient_bytes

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

        with track_applied_loras() as applied_clip_l_loras:
            clip_l_embeddings, clip_l_pooled_embeddings = self._clip_encode(
                context, self.clip_l, SD3_LORA_CLIP_L_PREFIX
            )
        with track_applied_loras() as applied_clip_g_loras:
            clip_g_embeddings, clip_g_pooled_embeddings = self._clip_encode(
                context, self.clip_g, SD3_LORA_CLIP_G_PREFIX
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
        clip_l_loras = extract_loras_metadata(applied_clip_l_loras, target="text_encoder_1")
        clip_g_loras = extract_loras_metadata(applied_clip_g_loras, target="text_encoder_2")
        loras = [*(clip_l_loras or ()), *(clip_g_loras or ())] or None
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
        # A GGUF build dequantizes each Linear per forward and a retained-FP8 build widens each one, transients
        # its resident size does not cover; both are zero for other builds.
        compute_dtype = t5_dtype_for_device(t5_text_encoder_info.compute_device)
        dequant_bytes = peak_dequant_transient_bytes(
            t5_text_encoder_info.model, compute_dtype
        ) + peak_fp8_cast_transient_bytes(t5_text_encoder_info.model, compute_dtype)
        with (
            t5_text_encoder_info.model_on_device(working_mem_bytes=dequant_bytes) as (_, t5_text_encoder),
            context.models.load(self.t5_encoder.tokenizer) as t5_tokenizer,
        ):
            context.util.signal_progress("Running T5 encoder")
            assert isinstance(t5_text_encoder, T5EncoderModel)
            assert isinstance(t5_tokenizer, T5Tokenizer)
            # Use the encoder's intended compute device, not its current parameter residency: partial loading may
            # have temporarily offloaded all weights to RAM, which would wrongly run the whole encode on the CPU.
            t5_device = t5_text_encoder_info.compute_device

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
        self, context: InvocationContext, clip_model: CLIPField, lora_prefix: str, tokenizer_max_length: int = 77
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode with one CLIP encoder. `lora_prefix` picks that encoder's layers out of an SD 3 LoRA, which keeps
        CLIP-L and CLIP-G apart: both name their modules `text_model.encoder.layers.N...`."""
        prompt = [self.prompt]

        clip_text_encoder_info = context.models.load(clip_model.text_encoder)
        with (
            clip_text_encoder_info.model_on_device() as (cached_weights, clip_text_encoder),
            context.models.load(clip_model.tokenizer) as clip_tokenizer,
            ExitStack() as exit_stack,
        ):
            context.util.signal_progress("Running CLIP encoder")
            assert isinstance(clip_text_encoder, (CLIPTextModel, CLIPTextModelWithProjection))
            assert isinstance(clip_tokenizer, CLIPTokenizer)
            # Use the encoder's intended compute device, not its current parameter residency: partial loading may
            # have temporarily offloaded all weights to RAM, which would wrongly run the whole encode on the CPU.
            clip_device = clip_text_encoder_info.compute_device

            clip_text_encoder_config = clip_text_encoder_info.config
            assert clip_text_encoder_config is not None

            # Apply LoRA models to the CLIP encoder.
            # Note: We apply the LoRA after the transformer has been moved to its target device for faster patching.
            if clip_text_encoder_config.format in [ModelFormat.Diffusers, ModelFormat.Checkpoint]:
                # The model is non-quantized, so we can apply the LoRA weights directly into the model.
                with track_patch_candidates() as on_patch_applied:
                    exit_stack.enter_context(
                        LayerPatcher.apply_smart_model_patches(
                            model=clip_text_encoder,
                            patches=self._clip_lora_iterator(context, clip_model),
                            prefix=lora_prefix,
                            dtype=clip_text_encoder.dtype,
                            cached_weights=cached_weights,
                            on_patch_applied=on_patch_applied,
                        )
                    )
            else:
                # There are currently no supported CLIP quantized models. Add support here if needed.
                raise ValueError(f"Unsupported model format: {clip_text_encoder_config.format}")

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

    def _clip_lora_iterator(self, context: InvocationContext, clip_model: CLIPField) -> Iterator[PatchSpec]:
        for lora in clip_model.loras:
            lora_info = context.models.load(lora.lora)
            assert isinstance(lora_info.model, ModelPatchRaw)
            record_candidate_lora(lora)
            yield (lora_info.model, lora.weight, lora_info.model_in_ram())
