from collections.abc import Mapping
from contextlib import ExitStack
from functools import partial
from typing import Any, Callable

import torch
from PIL.Image import Image
from transformers import LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor, TextIteratorStreamer

from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.streaming_generation import ProgressCallback, stream_generation

# First-token latency can be several seconds on large models.
STREAM_TIMEOUT = 120.0


class LlavaOnevisionPipeline:
    """A wrapper for a LLaVA Onevision model + processor."""

    def __init__(
        self,
        vllm_model: LlavaOnevisionForConditionalGeneration | LoadedModelWithoutConfig,
        processor: LlavaOnevisionProcessor,
    ):
        self._vllm_model = vllm_model
        self._processor = processor

    def run(
        self,
        prompt: str,
        images: list[Image],
        device: torch.device,
        dtype: torch.dtype | None = None,
        max_new_tokens: int = 400,
        progress_callback: ProgressCallback | None = None,
        *,
        is_canceled: Callable[[], bool] | None = None,
        worker_resources: ExitStack | None = None,
    ) -> str:
        tokenizer = self._processor.tokenizer
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=STREAM_TIMEOUT)
        return stream_generation(
            self._vllm_model,
            device=device,
            tokenizer=tokenizer,
            label="LLaVA OneVision image-to-prompt",
            timeout=STREAM_TIMEOUT,
            progress_callback=progress_callback,
            is_canceled=is_canceled,
            worker_resources=worker_resources,
            prepare_inputs=partial(self._prepare_inputs, prompt=prompt, images=images, device=device, dtype=dtype),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            streamer=streamer,
        )

    def _prepare_inputs(
        self,
        model: LlavaOnevisionForConditionalGeneration,
        prompt: str,
        images: list[Image],
        device: torch.device,
        dtype: torch.dtype | None,
    ) -> Mapping[str, Any]:
        if isinstance(self._vllm_model, LoadedModelWithoutConfig):
            if not isinstance(model, LlavaOnevisionForConditionalGeneration):
                raise TypeError(f"Expected LlavaOnevisionForConditionalGeneration, got {type(model).__name__}")
            dtype = model.dtype

        # TODO(ryand): Tune the max number of images that are useful for the model.
        if len(images) > 3:
            raise ValueError(
                f"{len(images)} images were provided as input to the LLaVA OneVision model. "
                "Pass <=3 images for good performance."
            )

        # Define a chat history and use `apply_chat_template` to get correctly formatted prompt.
        # "content" is a list of dicts with types "text" or "image".
        content = [{"type": "text", "text": prompt}]
        for _ in images:
            content.append({"type": "image"})

        conversation = [{"role": "user", "content": content}]
        formatted_prompt = self._processor.apply_chat_template(conversation, add_generation_prompt=True)
        return self._processor(images=images or None, text=formatted_prompt, return_tensors="pt").to(
            device=device, dtype=dtype
        )
