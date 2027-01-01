"""Share calibrated NVFP4 packs for the stock Qwen-Image image-stream Q/K/V."""

import torch
from diffusers.models.attention_processor import Attention
from diffusers.models.transformers.transformer_qwenimage import (
    QwenDoubleStreamAttnProcessor2_0,
    QwenImageTransformer2DModel,
    QwenImageTransformerBlock,
)

from invokeai.backend.quantization.model_projection_grouping import (
    GroupedAttentionProjections,
    LiveAttentionProcessorCall,
    image_group_is_profiled,
    is_nvfp4_projection,
    stock_method,
)

_IMAGE_PROJECTIONS = ("to_q", "to_k", "to_v")
_ATTENTION_FORWARD = stock_method(Attention, "forward")
_PROCESSOR_CALL = stock_method(QwenDoubleStreamAttnProcessor2_0, "__call__")


class _NVFP4QwenImageAttnProcessor(QwenDoubleStreamAttnProcessor2_0):
    def __call__(
        self, attn: Attention, hidden_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            type(self) is _NVFP4QwenImageAttnProcessor
            and type(self).__call__ is _NVFP4_PROCESSOR_CALL
            and "__call__" not in self.__dict__
            and _ATTENTION_FORWARD is not None
            and _PROCESSOR_CALL is not None
            and QwenDoubleStreamAttnProcessor2_0.__call__ is _PROCESSOR_CALL
            and type(attn) is Attention
            and attn.processor is self
            and hidden_states.ndim == 3
            and hidden_states.shape[0] == 1
            and getattr(attn.to_q, "input_scale", None) is not None
        ):
            modules = (attn.to_q, attn.to_k, attn.to_v)
            if image_group_is_profiled(
                hidden_states, modules, allow_calibrated=True, bias=True
            ) and not torch.is_autocast_enabled(hidden_states.device.type):
                attn = GroupedAttentionProjections(
                    attn, _ATTENTION_FORWARD, _IMAGE_PROJECTIONS, hidden_states, bias=True
                )
        return super().__call__(attn, hidden_states, *args, **kwargs)

    __call__ = LiveAttentionProcessorCall(QwenDoubleStreamAttnProcessor2_0, _PROCESSOR_CALL, __call__)


_NVFP4_PROCESSOR_CALL = _NVFP4QwenImageAttnProcessor.__call__


def install_nvfp4_projections(model: torch.nn.Module) -> None:
    """Install the grouping processor on eligible packed Qwen-Image blocks."""
    if (
        type(model) is not QwenImageTransformer2DModel
        or _ATTENTION_FORWARD is None
        or Attention.forward is not _ATTENTION_FORWARD
        or _PROCESSOR_CALL is None
        or QwenDoubleStreamAttnProcessor2_0.__call__ is not _PROCESSOR_CALL
    ):
        return
    for block in model.transformer_blocks:
        if type(block) is not QwenImageTransformerBlock or type(block.attn) is not Attention:
            continue
        attn = block.attn
        processor = attn.processor
        if (
            type(processor) is QwenDoubleStreamAttnProcessor2_0
            and "__call__" not in processor.__dict__
            and all(
                is_nvfp4_projection(module, bias=True) and getattr(module, "input_scale", None) is not None
                for module in (attn.to_q, attn.to_k, attn.to_v)
            )
        ):
            replacement = _NVFP4QwenImageAttnProcessor()
            replacement.__dict__.update(processor.__dict__)
            attn.set_processor(replacement)
