# Modified by InvokeAI. See LICENSE-HiDiffusion.txt.
import importlib.resources
import math
from typing import Any, Dict, Optional, Tuple, Type, Union

import torch
import torch.nn.functional as F
from diffusers.models.attention import _chunked_feed_forward
from diffusers.models.unets.unet_2d_condition import UNet2DConditionOutput
from diffusers.pipelines import auto_pipeline
from diffusers.utils import USE_PEFT_BACKEND, deprecate, scale_lora_layers, unscale_lora_layers
from diffusers.utils.torch_utils import apply_freeu, is_torch_version

from invokeai.backend.hidiffusion.utils import isinstance_str


def sd15_hidiffusion_key():
    modified_key = {}
    modified_key["down_module_key"] = ["down_blocks.0.downsamplers.0.conv"]
    modified_key["down_module_key_extra"] = ["down_blocks.1"]
    modified_key["up_module_key"] = ["up_blocks.2.upsamplers.0.conv"]
    modified_key["up_module_key_extra"] = ["up_blocks.2"]
    modified_key["windown_attn_module_key"] = [
        "down_blocks.0.attentions.0.transformer_blocks.0",
        "down_blocks.0.attentions.1.transformer_blocks.0",
        "up_blocks.3.attentions.0.transformer_blocks.0",
        "up_blocks.3.attentions.1.transformer_blocks.0",
        "up_blocks.3.attentions.2.transformer_blocks.0",
    ]
    return modified_key


def sdxl_hidiffusion_key():
    modified_key = {}
    modified_key["down_module_key"] = ["down_blocks.1"]
    modified_key["down_module_key_extra"] = ["down_blocks.1.downsamplers.0.conv"]
    modified_key["up_module_key"] = ["up_blocks.1"]
    modified_key["up_module_key_extra"] = ["up_blocks.0.upsamplers.0.conv"]
    modified_key["windown_attn_module_key"] = [
        "down_blocks.1.attentions.0.transformer_blocks.0",
        "down_blocks.1.attentions.0.transformer_blocks.1",
        "down_blocks.1.attentions.1.transformer_blocks.0",
        "down_blocks.1.attentions.1.transformer_blocks.1",
        "up_blocks.1.attentions.0.transformer_blocks.0",
        "up_blocks.1.attentions.0.transformer_blocks.1",
        "up_blocks.1.attentions.1.transformer_blocks.0",
        "up_blocks.1.attentions.1.transformer_blocks.1",
        "up_blocks.1.attentions.2.transformer_blocks.0",
        "up_blocks.1.attentions.2.transformer_blocks.1",
    ]

    return modified_key


def sdxl_turbo_hidiffusion_key():
    modified_key = {}
    modified_key["down_module_key"] = ["down_blocks.1"]
    modified_key["up_module_key"] = ["up_blocks.1"]
    modified_key["windown_attn_module_key"] = [
        "down_blocks.1.attentions.0.transformer_blocks.0",
        "down_blocks.1.attentions.0.transformer_blocks.1",
        "down_blocks.1.attentions.1.transformer_blocks.0",
        "down_blocks.1.attentions.1.transformer_blocks.1",
        "up_blocks.1.attentions.0.transformer_blocks.0",
        "up_blocks.1.attentions.0.transformer_blocks.1",
        "up_blocks.1.attentions.1.transformer_blocks.0",
        "up_blocks.1.attentions.1.transformer_blocks.1",
        "up_blocks.1.attentions.2.transformer_blocks.0",
        "up_blocks.1.attentions.2.transformer_blocks.1",
    ]

    return modified_key


# supported official model. If you use non-official model based on the following models/pipelines, hidiffusion will automatically select the best strategy to fit it.
supported_official_model = [
    "runwayml/stable-diffusion-v1-5",
    "stabilityai/stable-diffusion-2-1-base",
    "stabilityai/stable-diffusion-xl-base-1.0",
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    "stabilityai/sdxl-turbo",
]


# These names are retained from the upstream implementation. T1_ratio controls the primary RAU-Net
# stage, while T2_ratio controls the additional stage used at extreme resolutions. When both are
# nonzero, the T2_ratio cutoff occurs first even though the paper labels the transitions chronologically.
switching_threshold_ratio_dict = {
    "sd15_1024": {"T1_ratio": 0.4, "T2_ratio": 0.0},
    "sd15_2048": {"T1_ratio": 0.7, "T2_ratio": 0.3},
    "sdxl_2048": {"T1_ratio": 0.4, "T2_ratio": 0.0},
    "sdxl_4096": {"T1_ratio": 0.7, "T2_ratio": 0.3},
    "sdxl_turbo_1024": {"T1_ratio": 0.5, "T2_ratio": 0.0},
}

text_to_img_controlnet_switching_threshold_ratio_dict = {
    "sdxl_2048": {"T1_ratio": 0.5, "T2_ratio": 0.0},
}

is_aggressive_raunet = True
aggressive_step = 8

inpainting_is_aggressive_raunet = False
playground_is_aggressive_raunet = False

with importlib.resources.open_text(f"{__package__}.sd_module_key", "sd15_module_key.txt", encoding="utf-8") as f:
    sd15_module_key = f.read().splitlines()

with importlib.resources.open_text(f"{__package__}.sd_module_key", "sdxl_module_key.txt", encoding="utf-8") as f:
    sdxl_module_key = f.read().splitlines()


def _get_max_timesteps(info_dict: dict) -> int:
    """
    Helper function to get the maximum number of timesteps from a pipeline.
    """
    pipeline = info_dict["pipeline"]
    if hasattr(pipeline, "_num_timesteps"):
        return pipeline._num_timesteps
    else:
        return len(pipeline.scheduler.timesteps)


def _get_automatic_switching_threshold_ratio(module: torch.nn.Module, height: int, width: int, threshold: str) -> float:
    """Select the discrete model- and resolution-specific preset used by upstream HiDiffusion."""
    if module.model == "sdxl_turbo":
        return switching_threshold_ratio_dict["sdxl_turbo_1024"][threshold]

    if module.model == "sd15":
        preset_key = "sd15_1024" if height < 256 or width < 256 else "sd15_2048"
    elif module.model == "sdxl":
        preset_key = "sdxl_2048" if height < 512 or width < 512 else "sdxl_4096"
    else:
        raise ValueError("HiDiffusion only supports sd15, sd21, sdxl, and sdxl-turbo.")

    if module.model == "sdxl" and preset_key == "sdxl_2048" and module.info["text_to_img_controlnet"]:
        return text_to_img_controlnet_switching_threshold_ratio_dict[preset_key][threshold]
    return switching_threshold_ratio_dict[preset_key][threshold]


def _get_resolution_aware_switching_threshold_ratio(module: torch.nn.Module, height: int, width: int) -> float:
    """Resolve a manual override or the upstream discrete preset for the current latent size."""
    override = module.info["switching_threshold_overrides"].get(module.switching_threshold_ratio)
    ratio = (
        override
        if override is not None
        else _get_automatic_switching_threshold_ratio(module, height, width, module.switching_threshold_ratio)
    )

    if module.switching_threshold_ratio == "T2_ratio":
        t1_override = module.info["switching_threshold_overrides"].get("T1_ratio")
        t1_ratio = (
            t1_override
            if t1_override is not None
            else _get_automatic_switching_threshold_ratio(module, height, width, "T1_ratio")
        )
        if ratio > t1_ratio:
            raise ValueError("HiDiffusion T2 ratio must be less than or equal to the T1 ratio.")

    return ratio


def _uses_aggressive_raunet(module: torch.nn.Module, height: int, width: int) -> bool:
    """Return whether upstream's staged SDXL schedule applies to this generation."""
    if module.model != "sdxl" or (height >= 512 and width >= 512):
        return False
    if module.info["is_inpainting_task"]:
        return inpainting_is_aggressive_raunet
    if module.info["is_playground"]:
        return playground_is_aggressive_raunet
    return is_aggressive_raunet


def _get_raunet_step_range(module: torch.nn.Module, height: int, width: int) -> tuple[float, int, int]:
    """Resolve the active half-open step range for one patched RAU-Net module.

    At ordinary SDXL resolutions, upstream uses the extra (T2-position) modules first, then the
    primary (T1-position) modules. A manual T2 override replaces upstream's fixed 8/50 boundary so
    that InvokeAI's explicit T2 control remains effective. Phase boundaries are defined against the
    full denoising schedule and clipped to the partial range executed by img2img or inpainting.
    """
    ratio = _get_resolution_aware_switching_threshold_ratio(module, height, width)
    phase_start = 0.0
    phase_end = ratio

    if _uses_aggressive_raunet(module, height, width):
        t2_override = module.info["switching_threshold_overrides"].get("T2_ratio")
        early_ratio = aggressive_step / 50 if t2_override is None else t2_override
        if module.switching_threshold_ratio == "T1_ratio":
            phase_start = early_ratio
        else:
            phase_end = early_ratio

    full_timestep_count = module.info.get("full_timestep_count")
    if full_timestep_count is None:
        full_timestep_count = module.max_timestep
    start_step_index = module.info.get("start_step_index", 0)

    # Scheduler training-time fractions need not be linear in inference steps (e.g. Karras sigmas).
    # Use the actual slice offset selected by init_scheduler, in the same units as step_index.
    start = max(0, min(module.max_timestep, int(full_timestep_count * phase_start) - start_step_index))
    end = max(0, min(module.max_timestep, int(full_timestep_count * phase_end) - start_step_index))

    return ratio, start, end


def _get_current_step(module: torch.nn.Module) -> int:
    """Return the logical denoising step when managed by InvokeAI, or the upstream per-forward fallback."""
    step_index = module.info.get("step_index")
    return module.timestep if step_index is None else step_index


def _advance_fallback_step(module: torch.nn.Module) -> None:
    """Preserve upstream behavior for callers that do not provide a logical denoising step."""
    if module.info.get("step_index") is None:
        module.timestep = (module.timestep + 1) % module.max_timestep


def _resize_controlnet_residual(residual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Resize a ControlNet residual to the current HiDiffusion feature-map size."""
    return F.interpolate(residual, target.shape[-2:], mode="bicubic")


def _resize_adapter_residual(residual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Resize only the spatial dimensions of a T2I-Adapter residual for HiDiffusion."""
    if residual.shape[-2:] == target.shape[-2:]:
        return residual
    return F.adaptive_avg_pool2d(residual, output_size=target.shape[-2:])


def make_diffusers_unet_2d_condition(block_class):
    class unet_2d_condition(block_class):
        # Save for unpatching later
        _parent = block_class

        def forward(
            self,
            sample: torch.FloatTensor,
            timestep: Union[torch.Tensor, float, int],
            encoder_hidden_states: torch.Tensor,
            class_labels: Optional[torch.Tensor] = None,
            timestep_cond: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            cross_attention_kwargs: Optional[Dict[str, Any]] = None,
            added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
            down_block_additional_residuals: Optional[Tuple[torch.Tensor]] = None,
            mid_block_additional_residual: Optional[torch.Tensor] = None,
            down_intrablock_additional_residuals: Optional[Tuple[torch.Tensor]] = None,
            encoder_attention_mask: Optional[torch.Tensor] = None,
            return_dict: bool = True,
        ) -> Union[UNet2DConditionOutput, Tuple]:
            r"""
            The [`UNet2DConditionModel`] forward method.

            Args:
                sample (`torch.FloatTensor`):
                    The noisy input tensor with the following shape `(batch, channel, height, width)`.
                timestep (`torch.FloatTensor` or `float` or `int`): The number of timesteps to denoise an input.
                encoder_hidden_states (`torch.FloatTensor`):
                    The encoder hidden states with shape `(batch, sequence_length, feature_dim)`.
                class_labels (`torch.Tensor`, *optional*, defaults to `None`):
                    Optional class labels for conditioning. Their embeddings will be summed with the timestep embeddings.
                timestep_cond: (`torch.Tensor`, *optional*, defaults to `None`):
                    Conditional embeddings for timestep. If provided, the embeddings will be summed with the samples passed
                    through the `self.time_embedding` layer to obtain the timestep embeddings.
                attention_mask (`torch.Tensor`, *optional*, defaults to `None`):
                    An attention mask of shape `(batch, key_tokens)` is applied to `encoder_hidden_states`. If `1` the mask
                    is kept, otherwise if `0` it is discarded. Mask will be converted into a bias, which adds large
                    negative values to the attention scores corresponding to "discard" tokens.
                cross_attention_kwargs (`dict`, *optional*):
                    A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                    `self.processor` in
                    [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
                added_cond_kwargs: (`dict`, *optional*):
                    A kwargs dictionary containing additional embeddings that if specified are added to the embeddings that
                    are passed along to the UNet blocks.
                down_block_additional_residuals: (`tuple` of `torch.Tensor`, *optional*):
                    A tuple of tensors that if specified are added to the residuals of down unet blocks.
                mid_block_additional_residual: (`torch.Tensor`, *optional*):
                    A tensor that if specified is added to the residual of the middle unet block.
                encoder_attention_mask (`torch.Tensor`):
                    A cross-attention mask of shape `(batch, sequence_length)` is applied to `encoder_hidden_states`. If
                    `True` the mask is kept, otherwise if `False` it is discarded. Mask will be converted into a bias,
                    which adds large negative values to the attention scores corresponding to "discard" tokens.
                return_dict (`bool`, *optional*, defaults to `True`):
                    Whether or not to return a [`~models.unet_2d_condition.UNet2DConditionOutput`] instead of a plain
                    tuple.
                cross_attention_kwargs (`dict`, *optional*):
                    A kwargs dictionary that if specified is passed along to the [`AttnProcessor`].
                added_cond_kwargs: (`dict`, *optional*):
                    A kwargs dictionary containin additional embeddings that if specified are added to the embeddings that
                    are passed along to the UNet blocks.
                down_block_additional_residuals (`tuple` of `torch.Tensor`, *optional*):
                    additional residuals to be added to UNet long skip connections from down blocks to up blocks for
                    example from ControlNet side model(s)
                mid_block_additional_residual (`torch.Tensor`, *optional*):
                    additional residual to be added to UNet mid block output, for example from ControlNet side model
                down_intrablock_additional_residuals (`tuple` of `torch.Tensor`, *optional*):
                    additional residuals to be added within UNet down blocks, for example from T2I-Adapter side model(s)

            Returns:
                [`~models.unet_2d_condition.UNet2DConditionOutput`] or `tuple`:
                    If `return_dict` is True, an [`~models.unet_2d_condition.UNet2DConditionOutput`] is returned, otherwise
                    a `tuple` is returned where the first element is the sample tensor.
            """
            # By default samples have to be AT least a multiple of the overall upsampling factor.
            # The overall upsampling factor is equal to 2 ** (# num of upsampling layers).
            # However, the upsampling interpolation output size can be forced to fit any upsampling size
            # on the fly if necessary.
            default_overall_up_factor = 2**self.num_upsamplers

            # upsample size should be forwarded when sample is not a multiple of `default_overall_up_factor`
            forward_upsample_size = False
            upsample_size = None

            for dim in sample.shape[-2:]:
                if dim % default_overall_up_factor != 0:
                    # Forward upsample size to force interpolation output size.
                    forward_upsample_size = True
                    break

            # ensure attention_mask is a bias, and give it a singleton query_tokens dimension
            # expects mask of shape:
            #   [batch, key_tokens]
            # adds singleton query_tokens dimension:
            #   [batch,                    1, key_tokens]
            # this helps to broadcast it as a bias over attention scores, which will be in one of the following shapes:
            #   [batch,  heads, query_tokens, key_tokens] (e.g. torch sdp attn)
            #   [batch * heads, query_tokens, key_tokens] (e.g. xformers or classic attn)
            if attention_mask is not None:
                # assume that mask is expressed as:
                #   (1 = keep,      0 = discard)
                # convert mask into a bias that can be added to attention scores:
                #       (keep = +0,     discard = -10000.0)
                attention_mask = (1 - attention_mask.to(sample.dtype)) * -10000.0
                attention_mask = attention_mask.unsqueeze(1)

            # convert encoder_attention_mask to a bias the same way we do for attention_mask
            if encoder_attention_mask is not None:
                encoder_attention_mask = (1 - encoder_attention_mask.to(sample.dtype)) * -10000.0
                encoder_attention_mask = encoder_attention_mask.unsqueeze(1)

            # 0. center input if necessary
            if self.config.center_input_sample:
                sample = 2 * sample - 1.0

            # 1. time
            timesteps = timestep
            if not torch.is_tensor(timesteps):
                # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
                # This would be a good case for the `match` statement (Python 3.10+)
                is_mps = sample.device.type == "mps"
                if isinstance(timestep, float):
                    dtype = torch.float32 if is_mps else torch.float64
                else:
                    dtype = torch.int32 if is_mps else torch.int64
                timesteps = torch.tensor([timesteps], dtype=dtype, device=sample.device)
            elif len(timesteps.shape) == 0:
                timesteps = timesteps[None].to(sample.device)

            # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
            timesteps = timesteps.expand(sample.shape[0])

            t_emb = self.time_proj(timesteps)

            # `Timesteps` does not contain any weights and will always return f32 tensors
            # but time_embedding might actually be running in fp16. so we need to cast here.
            # there might be better ways to encapsulate this.
            t_emb = t_emb.to(dtype=sample.dtype)

            emb = self.time_embedding(t_emb, timestep_cond)
            aug_emb = None

            if self.class_embedding is not None:
                if class_labels is None:
                    raise ValueError("class_labels should be provided when num_class_embeds > 0")

                if self.config.class_embed_type == "timestep":
                    class_labels = self.time_proj(class_labels)

                    # `Timesteps` does not contain any weights and will always return f32 tensors
                    # there might be better ways to encapsulate this.
                    class_labels = class_labels.to(dtype=sample.dtype)

                class_emb = self.class_embedding(class_labels).to(dtype=sample.dtype)

                if self.config.class_embeddings_concat:
                    emb = torch.cat([emb, class_emb], dim=-1)
                else:
                    emb = emb + class_emb

            if self.config.addition_embed_type == "text":
                aug_emb = self.add_embedding(encoder_hidden_states)
            elif self.config.addition_embed_type == "text_image":
                # Kandinsky 2.1 - style
                if "image_embeds" not in added_cond_kwargs:
                    raise ValueError(
                        f"{self.__class__} has the config param `addition_embed_type` set to 'text_image' which requires the keyword argument `image_embeds` to be passed in `added_cond_kwargs`"
                    )

                image_embs = added_cond_kwargs.get("image_embeds")
                text_embs = added_cond_kwargs.get("text_embeds", encoder_hidden_states)
                aug_emb = self.add_embedding(text_embs, image_embs)
            elif self.config.addition_embed_type == "text_time":
                # SDXL - style
                if "text_embeds" not in added_cond_kwargs:
                    raise ValueError(
                        f"{self.__class__} has the config param `addition_embed_type` set to 'text_time' which requires the keyword argument `text_embeds` to be passed in `added_cond_kwargs`"
                    )
                text_embeds = added_cond_kwargs.get("text_embeds")
                if "time_ids" not in added_cond_kwargs:
                    raise ValueError(
                        f"{self.__class__} has the config param `addition_embed_type` set to 'text_time' which requires the keyword argument `time_ids` to be passed in `added_cond_kwargs`"
                    )
                time_ids = added_cond_kwargs.get("time_ids")
                time_embeds = self.add_time_proj(time_ids.flatten())
                time_embeds = time_embeds.reshape((text_embeds.shape[0], -1))
                add_embeds = torch.concat([text_embeds, time_embeds], dim=-1)
                add_embeds = add_embeds.to(emb.dtype)
                aug_emb = self.add_embedding(add_embeds)
            elif self.config.addition_embed_type == "image":
                # Kandinsky 2.2 - style
                if "image_embeds" not in added_cond_kwargs:
                    raise ValueError(
                        f"{self.__class__} has the config param `addition_embed_type` set to 'image' which requires the keyword argument `image_embeds` to be passed in `added_cond_kwargs`"
                    )
                image_embs = added_cond_kwargs.get("image_embeds")
                aug_emb = self.add_embedding(image_embs)
            elif self.config.addition_embed_type == "image_hint":
                # Kandinsky 2.2 - style
                if "image_embeds" not in added_cond_kwargs or "hint" not in added_cond_kwargs:
                    raise ValueError(
                        f"{self.__class__} has the config param `addition_embed_type` set to 'image_hint' which requires the keyword arguments `image_embeds` and `hint` to be passed in `added_cond_kwargs`"
                    )
                image_embs = added_cond_kwargs.get("image_embeds")
                hint = added_cond_kwargs.get("hint")
                aug_emb, hint = self.add_embedding(image_embs, hint)
                sample = torch.cat([sample, hint], dim=1)

            emb = emb + aug_emb if aug_emb is not None else emb

            if self.time_embed_act is not None:
                emb = self.time_embed_act(emb)

            if self.encoder_hid_proj is not None and self.config.encoder_hid_dim_type == "text_proj":
                encoder_hidden_states = self.encoder_hid_proj(encoder_hidden_states)
            elif self.encoder_hid_proj is not None and self.config.encoder_hid_dim_type == "text_image_proj":
                # Kadinsky 2.1 - style
                if "image_embeds" not in added_cond_kwargs:
                    raise ValueError(
                        f"{self.__class__} has the config param `encoder_hid_dim_type` set to 'text_image_proj' which requires the keyword argument `image_embeds` to be passed in  `added_conditions`"
                    )

                image_embeds = added_cond_kwargs.get("image_embeds")
                encoder_hidden_states = self.encoder_hid_proj(encoder_hidden_states, image_embeds)
            elif self.encoder_hid_proj is not None and self.config.encoder_hid_dim_type == "image_proj":
                # Kandinsky 2.2 - style
                if "image_embeds" not in added_cond_kwargs:
                    raise ValueError(
                        f"{self.__class__} has the config param `encoder_hid_dim_type` set to 'image_proj' which requires the keyword argument `image_embeds` to be passed in  `added_conditions`"
                    )
                image_embeds = added_cond_kwargs.get("image_embeds")
                encoder_hidden_states = self.encoder_hid_proj(image_embeds)
            elif self.encoder_hid_proj is not None and self.config.encoder_hid_dim_type == "ip_image_proj":
                if "image_embeds" not in added_cond_kwargs:
                    raise ValueError(
                        f"{self.__class__} has the config param `encoder_hid_dim_type` set to 'ip_image_proj' which requires the keyword argument `image_embeds` to be passed in  `added_conditions`"
                    )
                image_embeds = added_cond_kwargs.get("image_embeds")
                image_embeds = self.encoder_hid_proj(image_embeds).to(encoder_hidden_states.dtype)
                encoder_hidden_states = torch.cat([encoder_hidden_states, image_embeds], dim=1)

            # 2. pre-process
            sample = self.conv_in(sample)

            # 2.5 GLIGEN position net
            if cross_attention_kwargs is not None and cross_attention_kwargs.get("gligen", None) is not None:
                cross_attention_kwargs = cross_attention_kwargs.copy()
                gligen_args = cross_attention_kwargs.pop("gligen")
                cross_attention_kwargs["gligen"] = {"objs": self.position_net(**gligen_args)}

            # 3. down
            lora_scale = cross_attention_kwargs.get("scale", 1.0) if cross_attention_kwargs is not None else 1.0
            if USE_PEFT_BACKEND:
                # weight the lora layers by setting `lora_scale` for each PEFT layer
                scale_lora_layers(self, lora_scale)

            is_controlnet = mid_block_additional_residual is not None and down_block_additional_residuals is not None
            # using new arg down_intrablock_additional_residuals for T2I-Adapters, to distinguish from controlnets
            is_adapter = down_intrablock_additional_residuals is not None
            # maintain backward compatibility for legacy usage, where
            #       T2I-Adapter and ControlNet both use down_block_additional_residuals arg
            #       but can only use one or the other
            if not is_adapter and mid_block_additional_residual is None and down_block_additional_residuals is not None:
                deprecate(
                    "T2I should not use down_block_additional_residuals",
                    "1.3.0",
                    "Passing intrablock residual connections with `down_block_additional_residuals` is deprecated \
                        and will be removed in diffusers 1.3.0.  `down_block_additional_residuals` should only be used \
                        for ControlNet. Please make sure use `down_intrablock_additional_residuals` instead. ",
                    standard_warn=False,
                )
                down_intrablock_additional_residuals = down_block_additional_residuals
                is_adapter = True

            down_block_res_samples = (sample,)
            for downsample_block in self.down_blocks:
                if hasattr(downsample_block, "has_cross_attention") and downsample_block.has_cross_attention:
                    # For t2i-adapter CrossAttnDownBlock2D
                    additional_residuals = {}
                    if is_adapter and len(down_intrablock_additional_residuals) > 0:
                        adapter_residual = down_intrablock_additional_residuals.pop(0)
                        additional_residuals["additional_residuals"] = _resize_adapter_residual(
                            adapter_residual, sample
                        )

                    sample, res_samples = downsample_block(
                        hidden_states=sample,
                        temb=emb,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_mask=attention_mask,
                        cross_attention_kwargs=cross_attention_kwargs,
                        encoder_attention_mask=encoder_attention_mask,
                        **additional_residuals,
                    )
                else:
                    # sample, res_samples = downsample_block(hidden_states=sample, temb=emb, scale=lora_scale)
                    sample, res_samples = downsample_block(hidden_states=sample, temb=emb)
                    if is_adapter and len(down_intrablock_additional_residuals) > 0:
                        adapter_residual = down_intrablock_additional_residuals.pop(0)
                        sample += _resize_adapter_residual(adapter_residual, sample)

                down_block_res_samples += res_samples

            if is_controlnet:
                new_down_block_res_samples = ()

                for down_block_res_sample, down_block_additional_residual in zip(
                    down_block_res_samples, down_block_additional_residuals, strict=False
                ):
                    down_block_additional_residual = _resize_controlnet_residual(
                        down_block_additional_residual, down_block_res_sample
                    )
                    down_block_res_sample = down_block_res_sample + down_block_additional_residual
                    new_down_block_res_samples = new_down_block_res_samples + (down_block_res_sample,)

                down_block_res_samples = new_down_block_res_samples

            # 4. mid
            if self.mid_block is not None:
                if hasattr(self.mid_block, "has_cross_attention") and self.mid_block.has_cross_attention:
                    sample = self.mid_block(
                        sample,
                        emb,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_mask=attention_mask,
                        cross_attention_kwargs=cross_attention_kwargs,
                        encoder_attention_mask=encoder_attention_mask,
                    )
                else:
                    sample = self.mid_block(sample, emb)

                # To support T2I-Adapter-XL
                if is_adapter and len(down_intrablock_additional_residuals) > 0:
                    adapter_residual = down_intrablock_additional_residuals[0]
                    if sample.shape[:-2] == adapter_residual.shape[:-2]:
                        sample += _resize_adapter_residual(adapter_residual, sample)
                        down_intrablock_additional_residuals.pop(0)

            if is_controlnet:
                mid_block_additional_residual = _resize_controlnet_residual(mid_block_additional_residual, sample)
                sample = sample + mid_block_additional_residual

            # 5. up
            for i, upsample_block in enumerate(self.up_blocks):
                is_final_block = i == len(self.up_blocks) - 1

                res_samples = down_block_res_samples[-len(upsample_block.resnets) :]
                down_block_res_samples = down_block_res_samples[: -len(upsample_block.resnets)]

                # if we have not reached the final block and need to forward the
                # upsample size, we do it here
                if not is_final_block and forward_upsample_size:
                    upsample_size = down_block_res_samples[-1].shape[2:]

                if hasattr(upsample_block, "has_cross_attention") and upsample_block.has_cross_attention:
                    sample = upsample_block(
                        hidden_states=sample,
                        temb=emb,
                        res_hidden_states_tuple=res_samples,
                        encoder_hidden_states=encoder_hidden_states,
                        cross_attention_kwargs=cross_attention_kwargs,
                        upsample_size=upsample_size,
                        attention_mask=attention_mask,
                        encoder_attention_mask=encoder_attention_mask,
                    )
                else:
                    sample = upsample_block(
                        hidden_states=sample,
                        temb=emb,
                        res_hidden_states_tuple=res_samples,
                        upsample_size=upsample_size,
                        # scale=lora_scale,
                    )
                    # sample = upsample_block(
                    #     hidden_states=sample,
                    #     temb=emb,
                    #     res_hidden_states_tuple=res_samples,
                    #     upsample_size=upsample_size,
                    #     scale=lora_scale,
                    # )

            # 6. post-process
            if self.conv_norm_out:
                sample = self.conv_norm_out(sample)
                sample = self.conv_act(sample)
            sample = self.conv_out(sample)

            if USE_PEFT_BACKEND:
                # remove `lora_scale` from each PEFT layer
                unscale_lora_layers(self, lora_scale)

            if not return_dict:
                return (sample,)

            return UNet2DConditionOutput(sample=sample)

    return unet_2d_condition


def make_diffusers_transformer_block(
    block_class: Type[torch.nn.Module], generator: torch.Generator
) -> Type[torch.nn.Module]:
    # replace global self-attention with MSW-MSA
    class transformer_block(block_class):
        # Save for unpatching later
        _parent = block_class

        def forward(
            self,
            hidden_states: torch.FloatTensor,
            attention_mask: Optional[torch.FloatTensor] = None,
            encoder_hidden_states: Optional[torch.FloatTensor] = None,
            encoder_attention_mask: Optional[torch.FloatTensor] = None,
            timestep: Optional[torch.LongTensor] = None,
            cross_attention_kwargs: Dict[str, Any] = None,
            class_labels: Optional[torch.LongTensor] = None,
            added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
        ) -> torch.FloatTensor:
            # reference: https://github.com/microsoft/Swin-Transformer
            def window_partition(x, window_size, shift_size, H, W):
                """
                Args:
                    x: (B, H, W, C)
                    window_size (int): window size

                Returns:
                    windows: (num_windows*B, window_size, window_size, C)
                """
                B, N, C = x.shape
                x = x.view(B, H, W, C)
                if type(shift_size) is list or type(shift_size) is tuple:
                    if shift_size[0] > 0:
                        x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
                else:
                    if shift_size > 0:
                        x = torch.roll(x, shifts=(-shift_size, -shift_size), dims=(1, 2))
                x = x.view(B, 2, window_size[0], 2, window_size[1], C)
                windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size[0], window_size[1], C)
                windows = windows.view(-1, window_size[0] * window_size[1], C)
                return windows

            def window_reverse(windows, window_size, H, W, shift_size):
                """
                Args:
                    windows: (num_windows*B, window_size, window_size, C)
                    window_size (int): Window size
                    H (int): Height of image
                    W (int): Width of image

                Returns:
                    x: (B, H, W, C)
                """
                B, N, C = windows.shape
                windows = windows.view(-1, window_size[0], window_size[1], C)
                B = int(windows.shape[0] / 4)  # 2x2
                x = windows.view(B, 2, 2, window_size[0], window_size[1], -1)
                x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, window_size[0] * 2, window_size[1] * 2, -1)
                if type(shift_size) is list or type(shift_size) is tuple:
                    if shift_size[0] > 0:
                        x = torch.roll(x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2))
                else:
                    if shift_size > 0:
                        x = torch.roll(x, shifts=(shift_size, shift_size), dims=(1, 2))
                x = x.view(B, H * W, C)
                return x

            # Notice that normalization is always applied before the real computation in the following blocks.
            # 0. Self-Attention
            batch_size = hidden_states.shape[0]
            if self.use_ada_layer_norm:
                norm_hidden_states = self.norm1(hidden_states, timestep)
            elif self.use_ada_layer_norm_zero:
                norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(
                    hidden_states, timestep, class_labels, hidden_dtype=hidden_states.dtype
                )
            elif self.use_layer_norm:
                norm_hidden_states = self.norm1(hidden_states)
            elif self.use_ada_layer_norm_continuous:
                norm_hidden_states = self.norm1(hidden_states, added_cond_kwargs["pooled_text_emb"])
            elif self.use_ada_layer_norm_single:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                    self.scale_shift_table[None] + timestep.reshape(batch_size, 6, -1)
                ).chunk(6, dim=1)
                norm_hidden_states = self.norm1(hidden_states)
                norm_hidden_states = norm_hidden_states * (1 + scale_msa) + shift_msa
                norm_hidden_states = norm_hidden_states.squeeze(1)
            else:
                raise ValueError("Incorrect norm used")

            if self.pos_embed is not None:
                norm_hidden_states = self.pos_embed(norm_hidden_states)

            B, N, C = hidden_states.shape
            ori_H, ori_W = self.info["size"]
            downsample_ratio = round(((ori_H * ori_W) / N) ** 0.5)
            H, W = (math.ceil(ori_H / downsample_ratio), math.ceil(ori_W / downsample_ratio))
            # 2. Prepare GLIGEN inputs
            cross_attention_kwargs = cross_attention_kwargs.copy() if cross_attention_kwargs is not None else {}
            gligen_kwargs = cross_attention_kwargs.pop("gligen", None)

            use_window_attention = H % 2 == 0 and W % 2 == 0
            if use_window_attention:
                logical_step = self.info.get("step_index")
                if logical_step is None or self.__dict__.get("_hidiffusion_window_shift_step") != logical_step:
                    if generator is not None:
                        rand_num = torch.rand(1, generator=generator, device=generator.device)
                    else:
                        rand_num = torch.rand(1)
                    self._hidiffusion_window_shift_step = logical_step
                    self._hidiffusion_window_shift_bucket = min(int(rand_num.item() * 4), 3)

                shift_bucket = self._hidiffusion_window_shift_bucket
                window_size = (H // 2, W // 2)
                if shift_bucket == 0:
                    shift_size = (0, 0)
                elif shift_bucket == 1:
                    shift_size = (window_size[0] // 4, window_size[1] // 4)
                elif shift_bucket == 2:
                    shift_size = (window_size[0] // 4 * 2, window_size[1] // 4 * 2)
                else:
                    shift_size = (window_size[0] // 4 * 3, window_size[1] // 4 * 3)
                norm_hidden_states = window_partition(norm_hidden_states, window_size, shift_size, H, W)

            attn_output = self.attn1(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                attention_mask=attention_mask,
                **cross_attention_kwargs,
            )
            if self.use_ada_layer_norm_zero:
                attn_output = gate_msa.unsqueeze(1) * attn_output
            elif self.use_ada_layer_norm_single:
                attn_output = gate_msa * attn_output

            if use_window_attention:
                attn_output = window_reverse(attn_output, window_size, H, W, shift_size)

            hidden_states = attn_output + hidden_states
            if hidden_states.ndim == 4:
                hidden_states = hidden_states.squeeze(1)

            # 2.5 GLIGEN Control
            if gligen_kwargs is not None:
                hidden_states = self.fuser(hidden_states, gligen_kwargs["objs"])

            # 3. Cross-Attention
            if self.attn2 is not None:
                if self.use_ada_layer_norm:
                    norm_hidden_states = self.norm2(hidden_states, timestep)
                elif self.use_ada_layer_norm_zero or self.use_layer_norm:
                    norm_hidden_states = self.norm2(hidden_states)
                elif self.use_ada_layer_norm_single:
                    # For PixArt norm2 isn't applied here:
                    # https://github.com/PixArt-alpha/PixArt-alpha/blob/0f55e922376d8b797edd44d25d0e7464b260dcab/diffusion/model/nets/PixArtMS.py#L70C1-L76C103
                    norm_hidden_states = hidden_states
                elif self.use_ada_layer_norm_continuous:
                    norm_hidden_states = self.norm2(hidden_states, added_cond_kwargs["pooled_text_emb"])
                else:
                    raise ValueError("Incorrect norm")

                if self.pos_embed is not None and self.use_ada_layer_norm_single is False:
                    norm_hidden_states = self.pos_embed(norm_hidden_states)

                attn_output = self.attn2(
                    norm_hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=encoder_attention_mask,
                    **cross_attention_kwargs,
                )
                hidden_states = attn_output + hidden_states

            # 4. Feed-forward
            if self.use_ada_layer_norm_continuous:
                norm_hidden_states = self.norm3(hidden_states, added_cond_kwargs["pooled_text_emb"])
            elif not self.use_ada_layer_norm_single:
                norm_hidden_states = self.norm3(hidden_states)

            if self.use_ada_layer_norm_zero:
                norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]

            if self.use_ada_layer_norm_single:
                norm_hidden_states = self.norm2(hidden_states)
                norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp

            if self._chunk_size is not None:
                # "feed_forward_chunk_size" can be used to save memory
                ff_output = _chunked_feed_forward(self.ff, norm_hidden_states, self._chunk_dim, self._chunk_size)
                # ff_output = _chunked_feed_forward(
                #     self.ff, norm_hidden_states, self._chunk_dim, self._chunk_size, lora_scale=lora_scale
                # )
            else:
                ff_output = self.ff(norm_hidden_states)
                # ff_output = self.ff(norm_hidden_states, scale=lora_scale)

            if self.use_ada_layer_norm_zero:
                ff_output = gate_mlp.unsqueeze(1) * ff_output
            elif self.use_ada_layer_norm_single:
                ff_output = gate_mlp * ff_output

            hidden_states = ff_output + hidden_states
            if hidden_states.ndim == 4:
                hidden_states = hidden_states.squeeze(1)

            return hidden_states

    return transformer_block


def make_diffusers_cross_attn_down_block(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    # replace conventional downsampler with resolution-aware downsampler
    class cross_attn_down_block(block_class):
        # Save for unpatching later
        _parent = block_class
        timestep = 0
        T1_ratio = 0
        T1_start = 0
        T1_end = 0
        T1 = 0  # to avoid confict with sdxl-turbo
        max_timestep = 50
        info: dict = None
        model: str = None

        def forward(
            self,
            hidden_states: torch.FloatTensor,
            temb: Optional[torch.FloatTensor] = None,
            encoder_hidden_states: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            cross_attention_kwargs: Optional[Dict[str, Any]] = None,
            encoder_attention_mask: Optional[torch.FloatTensor] = None,
            additional_residuals: Optional[torch.FloatTensor] = None,
        ) -> Tuple[torch.FloatTensor, Tuple[torch.FloatTensor, ...]]:
            self.max_timestep = _get_max_timesteps(self.info)
            ori_H, ori_W = self.info["size"]
            self.T1_ratio, self.T1_start, self.T1_end = _get_raunet_step_range(self, ori_H, ori_W)
            self.T1 = self.T1_end

            output_states = ()

            blocks = list(zip(self.resnets, self.attentions, strict=False))

            for i, (resnet, attn) in enumerate(blocks):
                if self.training and self.gradient_checkpointing:

                    def create_custom_forward(module, return_dict=None):
                        def custom_forward(*inputs):
                            if return_dict is not None:
                                return module(*inputs, return_dict=return_dict)
                            else:
                                return module(*inputs)

                        return custom_forward

                    ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                    hidden_states = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(resnet),
                        hidden_states,
                        temb,
                        **ckpt_kwargs,
                    )
                    hidden_states = attn(
                        hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        cross_attention_kwargs=cross_attention_kwargs,
                        attention_mask=attention_mask,
                        encoder_attention_mask=encoder_attention_mask,
                        return_dict=False,
                    )[0]
                else:
                    # hidden_states = resnet(hidden_states, temb, scale=lora_scale)
                    hidden_states = resnet(hidden_states, temb)
                    hidden_states = attn(
                        hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        cross_attention_kwargs=cross_attention_kwargs,
                        attention_mask=attention_mask,
                        encoder_attention_mask=encoder_attention_mask,
                        return_dict=False,
                    )[0]

                # apply additional residuals to the output of the last pair of resnet and attention blocks
                if i == len(blocks) - 1 and additional_residuals is not None:
                    additional_residuals = _resize_adapter_residual(additional_residuals, hidden_states)
                    hidden_states = hidden_states + additional_residuals

                if i == 0:
                    current_step = _get_current_step(self)
                    if self.T1_start <= current_step < self.T1_end:
                        self.info["upsample_size"] = (hidden_states.shape[2], hidden_states.shape[3])
                        hidden_states = F.avg_pool2d(hidden_states, kernel_size=(2, 2), ceil_mode=True)
                output_states = output_states + (hidden_states,)

            if self.downsamplers is not None:
                for downsampler in self.downsamplers:
                    hidden_states = downsampler(hidden_states)
                    # hidden_states = downsampler(hidden_states, scale=lora_scale)

                output_states = output_states + (hidden_states,)

            _advance_fallback_step(self)

            return hidden_states, output_states

    return cross_attn_down_block


def make_diffusers_cross_attn_up_block(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    # replace conventional downsampler with resolution-aware downsampler
    class cross_attn_up_block(block_class):
        # Save for unpatching later
        _parent = block_class
        timestep = 0
        T1_ratio = 0
        T1_start = 0
        T1_end = 0
        T1 = 0  # to avoid confict with sdxl-turbo
        max_timestep = 50

        def forward(
            self,
            hidden_states: torch.FloatTensor,
            res_hidden_states_tuple: Tuple[torch.FloatTensor, ...],
            temb: Optional[torch.FloatTensor] = None,
            encoder_hidden_states: Optional[torch.FloatTensor] = None,
            cross_attention_kwargs: Optional[Dict[str, Any]] = None,
            upsample_size: Optional[int] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            encoder_attention_mask: Optional[torch.FloatTensor] = None,
        ) -> torch.FloatTensor:
            self.max_timestep = _get_max_timesteps(self.info)
            ori_H, ori_W = self.info["size"]
            self.T1_ratio, self.T1_start, self.T1_end = _get_raunet_step_range(self, ori_H, ori_W)
            self.T1 = self.T1_end

            is_freeu_enabled = (
                getattr(self, "s1", None)
                and getattr(self, "s2", None)
                and getattr(self, "b1", None)
                and getattr(self, "b2", None)
            )

            for i, (resnet, attn) in enumerate(zip(self.resnets, self.attentions, strict=False)):
                # pop res hidden states
                res_hidden_states = res_hidden_states_tuple[-1]
                res_hidden_states_tuple = res_hidden_states_tuple[:-1]

                # FreeU: Only operate on the first two stages
                if is_freeu_enabled:
                    hidden_states, res_hidden_states = apply_freeu(
                        self.resolution_idx,
                        hidden_states,
                        res_hidden_states,
                        s1=self.s1,
                        s2=self.s2,
                        b1=self.b1,
                        b2=self.b2,
                    )

                hidden_states = torch.cat([hidden_states, res_hidden_states], dim=1)

                if self.training and self.gradient_checkpointing:

                    def create_custom_forward(module, return_dict=None):
                        def custom_forward(*inputs):
                            if return_dict is not None:
                                return module(*inputs, return_dict=return_dict)
                            else:
                                return module(*inputs)

                        return custom_forward

                    ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                    hidden_states = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(resnet),
                        hidden_states,
                        temb,
                        **ckpt_kwargs,
                    )
                    hidden_states = attn(
                        hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        cross_attention_kwargs=cross_attention_kwargs,
                        attention_mask=attention_mask,
                        encoder_attention_mask=encoder_attention_mask,
                        return_dict=False,
                    )[0]
                else:
                    hidden_states = resnet(hidden_states, temb)
                    # hidden_states = resnet(hidden_states, temb, scale=lora_scale)
                    hidden_states = attn(
                        hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        cross_attention_kwargs=cross_attention_kwargs,
                        attention_mask=attention_mask,
                        encoder_attention_mask=encoder_attention_mask,
                        return_dict=False,
                    )[0]

                    if i == 1:
                        current_step = _get_current_step(self)
                        if self.T1_start <= current_step < self.T1_end:
                            hidden_states = F.interpolate(
                                hidden_states, size=self.info["upsample_size"], mode="bicubic"
                            )
            if self.upsamplers is not None:
                for upsampler in self.upsamplers:
                    hidden_states = upsampler(hidden_states, upsample_size)
                    # hidden_states = upsampler(hidden_states, upsample_size, scale=lora_scale)

            _advance_fallback_step(self)

            return hidden_states

    return cross_attn_up_block


def make_diffusers_downsampler_block(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    # replace conventional downsampler with resolution-aware downsampler
    class downsampler_block(block_class):
        # Save for unpatching later
        _parent = block_class
        T1_ratio = 0
        T1_start = 0
        T1_end = 0
        T1 = 0
        timestep = 0
        max_timestep = 50

        def forward(self, hidden_states: torch.Tensor, scale=1.0) -> torch.Tensor:
            self.max_timestep = _get_max_timesteps(self.info)
            ori_H, ori_W = self.info["size"]
            self.T1_ratio, self.T1_start, self.T1_end = _get_raunet_step_range(self, ori_H, ori_W)
            self.T1 = self.T1_end
            stride = self.stride
            padding = self.padding
            dilation = self.dilation
            if self.T1_start <= _get_current_step(self) < self.T1_end:
                stride = (4, 4)
                padding = (2, 2)
                dilation = (2, 2)

            hidden_states = F.conv2d(hidden_states, self.weight, self.bias, stride, padding, dilation, self.groups)
            _advance_fallback_step(self)
            return hidden_states

    return downsampler_block


def make_diffusers_upsampler_block(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    # replace conventional upsampler with resolution-aware downsampler
    class upsampler_block(block_class):
        # Save for unpatching later
        _parent = block_class
        T1_ratio = 0
        T1_start = 0
        T1_end = 0
        T1 = 0
        timestep = 0
        max_timestep = 50
        info: dict = None

        def forward(self, hidden_states: torch.Tensor, scale=1.0) -> torch.Tensor:
            self.max_timestep = _get_max_timesteps(self.info)
            ori_H, ori_W = self.info["size"]
            self.T1_ratio, self.T1_start, self.T1_end = _get_raunet_step_range(self, ori_H, ori_W)
            self.T1 = self.T1_end
            _advance_fallback_step(self)

            return F.conv2d(
                hidden_states, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups
            )

    return upsampler_block


def hook_diffusion_model(model: torch.nn.Module):
    """Adds a forward pre hook to get the image size. This hook can be removed with remove_hidiffusion."""

    def hook(module, args):
        module.info["size"] = (args[0].shape[2], args[0].shape[3])
        return None

    model.info["hooks"].append(model.register_forward_pre_hook(hook))


_HIDIFFUSION_RUNTIME_ATTRIBUTES = (
    "timestep",
    "T1_ratio",
    "T1_start",
    "T1_end",
    "T1",
    "max_timestep",
    "ori_stride",
    "ori_padding",
    "ori_dilation",
    "_hidiffusion_window_shift_step",
    "_hidiffusion_window_shift_bucket",
)
_HIDIFFUSION_STATE_ATTRIBUTES = (
    "stride",
    "padding",
    "dilation",
    *_HIDIFFUSION_RUNTIME_ATTRIBUTES,
    "switching_threshold_ratio",
    "model",
    "info",
)
_HIDIFFUSION_STATE_SNAPSHOT = "_hidiffusion_original_state"


def _snapshot_hidiffusion_state(module: torch.nn.Module) -> None:
    """Snapshot module state that HiDiffusion may mutate."""
    if _HIDIFFUSION_STATE_SNAPSHOT in module.__dict__:
        return
    module.__dict__[_HIDIFFUSION_STATE_SNAPSHOT] = {
        attribute: (attribute in module.__dict__, module.__dict__.get(attribute))
        for attribute in _HIDIFFUSION_STATE_ATTRIBUTES
    }


def _reset_hidiffusion_runtime_state(module: torch.nn.Module) -> None:
    """Clear runtime state left on a cached module by a previous HiDiffusion patch."""
    for attribute, original_attribute in (
        ("stride", "ori_stride"),
        ("padding", "ori_padding"),
        ("dilation", "ori_dilation"),
    ):
        if original_attribute in module.__dict__:
            setattr(module, attribute, module.__dict__[original_attribute])

    for attribute in _HIDIFFUSION_RUNTIME_ATTRIBUTES:
        module.__dict__.pop(attribute, None)


def _restore_hidiffusion_state(module: torch.nn.Module) -> None:
    """Restore the exact per-module state captured before HiDiffusion was applied."""
    snapshot = module.__dict__.pop(_HIDIFFUSION_STATE_SNAPSHOT, None)
    if snapshot is None:
        _reset_hidiffusion_runtime_state(module)
        return

    for attribute, (was_present, value) in snapshot.items():
        if was_present:
            setattr(module, attribute, value)
        else:
            module.__dict__.pop(attribute, None)


def apply_hidiffusion(
    model: torch.nn.Module,
    apply_raunet: bool = True,
    apply_window_attn: bool = True,
    is_playground=False,
    generator: torch.Generator | None = None,
    has_controlnet: bool = False,
    has_t2i_adapter: bool = False,
    is_controlnet_text_to_image: bool = False,
    t1_ratio: float | None = None,
    t2_ratio: float | None = None,
    is_inpainting_task: bool | None = None,
    full_timestep_count: int | None = None,
    start_step_index: int = 0,
):
    """
    model: diffusers model. We support SD 1.5, 2.1, XL, XL Turbo.

    apply_raunet: whether to apply RAU-Net

    apply_window_attn: whether to apply MSW-MSA.
    """

    # Make sure the module is not currently patched
    remove_hidiffusion(model)

    is_diffusers = isinstance_str(model, "DiffusionPipeline") or isinstance_str(model, "ModelMixin")

    if not is_diffusers:
        raise RuntimeError("Provided model was not a diffusers model/pipeline, as expected.")

    diffusion_model = model.unet if hasattr(model, "unet") else model

    if (has_controlnet or has_t2i_adapter) and apply_raunet:
        make_block_fn = make_diffusers_unet_2d_condition
        diffusion_model.__class__ = make_block_fn(diffusion_model.__class__)

    for _, module in diffusion_model.named_modules():
        _snapshot_hidiffusion_state(module)

    # Hack, avoid non-square problem. See unet_2d_condition.py in diffusers
    diffusion_model.num_upsamplers += 12

    name_or_path = getattr(model, "name_or_path", None) or getattr(model, "_name_or_path", "")
    diffusion_model_module_key = []
    if name_or_path not in supported_official_model:
        for key, _module in diffusion_model.named_modules():
            diffusion_model_module_key.append(key)
        if set(sd15_module_key) < set(diffusion_model_module_key):
            name_or_path = "runwayml/stable-diffusion-v1-5"
        elif set(sdxl_module_key) < set(diffusion_model_module_key):
            name_or_path = "stabilityai/stable-diffusion-xl-base-1.0"

    detected_inpainting_task = model.__class__ in auto_pipeline.AUTO_INPAINT_PIPELINES_MAPPING.values()
    diffusion_model.info = {
        "size": None,
        "upsample_size": None,
        "hooks": [],
        "text_to_img_controlnet": has_controlnet and is_controlnet_text_to_image,
        "is_inpainting_task": detected_inpainting_task if is_inpainting_task is None else is_inpainting_task,
        "is_playground": is_playground,
        "step_index": None,
        "pipeline": model,
        "switching_threshold_overrides": {"T1_ratio": t1_ratio, "T2_ratio": t2_ratio},
        "full_timestep_count": full_timestep_count,
        "start_step_index": start_step_index,
    }
    model.info = diffusion_model.info
    hook_diffusion_model(diffusion_model)

    if name_or_path in ["runwayml/stable-diffusion-v1-5", "stabilityai/stable-diffusion-2-1-base"]:
        modified_key = sd15_hidiffusion_key()
        for key, module in diffusion_model.named_modules():
            if apply_raunet and key in modified_key["down_module_key"]:
                _reset_hidiffusion_runtime_state(module)
                make_block_fn = make_diffusers_downsampler_block
                module.__class__ = make_block_fn(module.__class__)
                module.switching_threshold_ratio = "T1_ratio"
            if apply_raunet and key in modified_key["down_module_key_extra"]:
                _reset_hidiffusion_runtime_state(module)
                make_block_fn = make_diffusers_cross_attn_down_block
                module.__class__ = make_block_fn(module.__class__)
                module.switching_threshold_ratio = "T2_ratio"
            if apply_raunet and key in modified_key["up_module_key"]:
                _reset_hidiffusion_runtime_state(module)
                make_block_fn = make_diffusers_upsampler_block
                module.__class__ = make_block_fn(module.__class__)
                module.switching_threshold_ratio = "T1_ratio"
            if apply_raunet and key in modified_key["up_module_key_extra"]:
                _reset_hidiffusion_runtime_state(module)
                make_block_fn = make_diffusers_cross_attn_up_block
                module.__class__ = make_block_fn(module.__class__)
                module.switching_threshold_ratio = "T2_ratio"
            if apply_window_attn and key in modified_key["windown_attn_module_key"]:
                make_block_fn = make_diffusers_transformer_block
                module.__class__ = make_block_fn(module.__class__, generator)
            module.model = "sd15"
            module.info = diffusion_model.info

    elif name_or_path in [
        "stabilityai/stable-diffusion-xl-base-1.0",
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    ]:
        modified_key = sdxl_hidiffusion_key()
        for key, module in diffusion_model.named_modules():
            if apply_raunet and key in modified_key["down_module_key"]:
                _reset_hidiffusion_runtime_state(module)
                make_block_fn = make_diffusers_cross_attn_down_block
                module.__class__ = make_block_fn(module.__class__)
                module.switching_threshold_ratio = "T1_ratio"

            if apply_raunet and key in modified_key["down_module_key_extra"]:
                _reset_hidiffusion_runtime_state(module)
                make_block_fn = make_diffusers_downsampler_block
                module.__class__ = make_block_fn(module.__class__)
                module.switching_threshold_ratio = "T2_ratio"

            if apply_raunet and key in modified_key["up_module_key"]:
                _reset_hidiffusion_runtime_state(module)
                make_block_fn = make_diffusers_cross_attn_up_block
                module.__class__ = make_block_fn(module.__class__)
                module.switching_threshold_ratio = "T1_ratio"

            if apply_raunet and key in modified_key["up_module_key_extra"]:
                _reset_hidiffusion_runtime_state(module)
                make_block_fn = make_diffusers_upsampler_block
                module.__class__ = make_block_fn(module.__class__)
                module.switching_threshold_ratio = "T2_ratio"

            if apply_window_attn and key in modified_key["windown_attn_module_key"]:
                make_block_fn = make_diffusers_transformer_block
                module.__class__ = make_block_fn(module.__class__, generator)
            module.model = "sdxl"
            module.info = diffusion_model.info

    elif name_or_path == "stabilityai/sdxl-turbo":
        modified_key = sdxl_turbo_hidiffusion_key()
        for key, module in diffusion_model.named_modules():
            if apply_raunet and key in modified_key["down_module_key"]:
                _reset_hidiffusion_runtime_state(module)
                make_block_fn = make_diffusers_cross_attn_down_block
                module.__class__ = make_block_fn(module.__class__)
                module.switching_threshold_ratio = "T1_ratio"

            if apply_raunet and key in modified_key["up_module_key"]:
                _reset_hidiffusion_runtime_state(module)
                make_block_fn = make_diffusers_cross_attn_up_block
                module.__class__ = make_block_fn(module.__class__)
                module.switching_threshold_ratio = "T1_ratio"

            if apply_window_attn and key in modified_key["windown_attn_module_key"]:
                make_block_fn = make_diffusers_transformer_block
                module.__class__ = make_block_fn(module.__class__, generator)

            module.model = "sdxl_turbo"
            module.info = diffusion_model.info
    else:
        raise Exception(
            f"{name_or_path} is not a supported model. HiDiffusion now only supports runwayml/stable-diffusion-v1-5, stabilityai/stable-diffusion-2-1-base, stabilityai/stable-diffusion-xl-base-1.0, stabilityai/sdxl-turbo, diffusers/stable-diffusion-xl-1.0-inpainting-0.1 and their derivative models/pipelines."
        )
    return model


def remove_hidiffusion(model: torch.nn.Module):
    """Removes hidiffusion from a Diffusion module if it was already patched."""
    # For diffusers
    model = model.unet if hasattr(model, "unet") else model

    for _, module in model.named_modules():
        if hasattr(module, "info"):
            for hook in module.info["hooks"]:
                hook.remove()
            module.info["hooks"].clear()

        is_patched = hasattr(module, "_parent")
        if _HIDIFFUSION_STATE_SNAPSHOT in module.__dict__:
            _restore_hidiffusion_state(module)
        elif is_patched:
            _reset_hidiffusion_runtime_state(module)

        if is_patched:
            module.__class__ = module._parent

    return model
