"""The Ideogram 4.6 prompt: ``Ideogram46Pipeline.encode_prompt``'s template around the shared Qwen3-VL encoder pass."""

from __future__ import annotations

import torch

from invokeai.backend.ideogram4.text_encoding import MAX_TEXT_TOKENS, encode_qwen3vl_text


def ideogram46_prompt_text(prompt: str, *, with_reference_images: bool) -> str:
    """The chat text the pipeline tokenizes.

    The user turn is closed either way. For an edit the reference tokens continue it, so the assistant turn is opened
    only when there are no reference images.
    """
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if not with_reference_images:
        text += "<|im_start|>assistant\n"
    return text


def encode_ideogram46_prompt(
    prompt: str,
    tokenizer,
    text_encoder,
    *,
    with_reference_images: bool,
    max_text_tokens: int = MAX_TEXT_TOKENS,
    device: torch.device | None = None,
) -> torch.Tensor:
    """The ``(num_text_tokens, 53248)`` float32 features of one prompt, on ``device``.

    ``max_text_tokens`` is the pipeline's ``max_sequence_length`` (2048). The pipeline pads a batch to its longest
    prompt; a single prompt has nothing to pad.
    """
    text = ideogram46_prompt_text(prompt, with_reference_images=with_reference_images)
    return encode_qwen3vl_text(text, tokenizer, text_encoder, max_text_tokens=max_text_tokens, device=device)
