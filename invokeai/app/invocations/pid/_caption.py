"""Caption encoding shared by the PiD decoders and upscaler."""

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from invokeai.app.invocations.model import Gemma2EncoderField
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager
from invokeai.backend.pid.decode import encode_caption_for_pid
from invokeai.backend.util.devices import TorchDevice


def encode_pid_caption(
    context: InvocationContext, gemma: Gemma2EncoderField, prompt: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Park the caption on the CPU and release Gemma's handles before loading the decoder.

    Raises ``CanceledException`` once Gemma is released if the session was canceled meanwhile, so a canceled node
    does not go on to load the decoder.
    """
    encoder_info = context.models.load(gemma.text_encoder)
    tokenizer_info = context.models.load(gemma.tokenizer)
    with encoder_info.model_on_device() as (_, encoder), tokenizer_info.model_on_device() as (_, tokenizer):
        if not isinstance(encoder, PreTrainedModel):
            raise TypeError(f"Expected PreTrainedModel for Gemma encoder, got {type(encoder).__name__}.")
        if not isinstance(tokenizer, PreTrainedTokenizerBase):
            raise TypeError(f"Expected PreTrainedTokenizerBase for Gemma tokenizer, got {type(tokenizer).__name__}.")

        # Partial loading can leave the first parameter on the CPU even when Gemma runs on the GPU.
        device = encoder_info.compute_device
        dtype = TorchDevice.choose_bfloat16_safe_dtype(device)
        context.util.signal_progress("Encoding caption with Gemma-2")
        embeddings, mask = encode_caption_for_pid(
            [prompt], tokenizer=tokenizer, encoder=encoder, device=device, dtype=dtype
        )
        embeddings = embeddings.detach().to("cpu")
        mask = mask.detach().to("cpu")
    del encoder, tokenizer

    # The allocator can still hold caption temporaries when no encoder weights needed moving.
    context.models.offload_from_vram(gemma.text_encoder)
    MemoryManager.reclaim_unused_memory(collect_cycles=False)
    if context.util.is_canceled():
        raise CanceledException
    return embeddings, mask
