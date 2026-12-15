"""Cache-backed SenseNova self-correction inference."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
from torch import nn

from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel
from invokeai.backend.sensenova.checkpoint import (
    get_sensenova_language_head_size,
    get_sensenova_vision_encoder_size,
)
from invokeai.backend.sensenova.interleaved_sampling import (
    generate_self_corrected_image,
    tokenize_interleaved_prefixes,
)
from invokeai.backend.sensenova.sampling import (
    validate_image_size,
    validate_vision_image_size,
)
from invokeai.backend.sensenova.working_memory import (
    estimate_interleaved_working_memory_bytes,
)


@torch.no_grad()
def run_self_correction(
    context: InvocationContext,
    identifier: ModelIdentifierField,
    prompt: str,
    *,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    seed: int,
    timestep_shift: float = 3.0,
    max_images: int = 2,
    max_new_tokens: int = 1024,
    step_callback: Callable[[int, int, torch.Tensor], None] | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Run native self-correction through independently cached components."""

    def cancel() -> None:
        if check_cancel is not None:
            check_cancel()

    cancel()

    config = context.models.get_config(identifier)
    model_path = context.models.get_absolute_path(config)

    # Inspect checkpoint sizes without materializing auxiliary weights.
    head_bytes = get_sensenova_language_head_size(model_path)

    vision_bytes = get_sensenova_vision_encoder_size(model_path) if max_images > 1 else 0

    cancel()

    tokenizer_handle = context.models.load(identifier, SubModelType.Tokenizer)

    with tokenizer_handle.model_in_ram() as tokenizer:
        cancel()

        main_handle = context.models.load(identifier)
        model = main_handle.model

        if not isinstance(model, NEOChatModel):
            raise ValueError("Expected a SenseNova NEO-unify model.")

        device = main_handle.compute_device

        validate_image_size(
            width,
            height,
            model.patch_size * int(1 / model.downsample_ratio),
        )

        validate_vision_image_size(model, width, height)

        positive_ids, image_ids = tokenize_interleaved_prefixes(
            model,
            tokenizer,
            prompt,
            cfg_scale=cfg_scale,
        )

        workspace = estimate_interleaved_working_memory_bytes(
            model,
            width=width,
            height=height,
            positive_tokens=positive_ids.shape[1],
            image_conditioned_tokens=(image_ids.shape[1] if image_ids is not None else 0),
            max_images=max_images,
            max_new_tokens=max_new_tokens,
            device=device,
        )

        del positive_ids, image_ids

        # Only one auxiliary component is locked at a time.
        initial_reservation = workspace + max(head_bytes, vision_bytes)

        def remaining_workspace(live_bytes: int) -> int:
            return max(0, workspace - live_bytes)

        @contextmanager
        def language_context(live_bytes: int) -> Iterator[nn.Module]:
            cancel()

            handle = context.models.load(identifier, SubModelType.LanguageModelHead)

            if handle.compute_device != device:
                raise ValueError("SenseNova language head must use the main model device.")

            with handle.model_on_device(
                working_mem_bytes=remaining_workspace(live_bytes),
            ) as (_, head):
                if not isinstance(head, nn.Module):
                    raise ValueError("Expected a SenseNova language output head.")

                cancel()
                yield head

        @contextmanager
        def vision_context(
            live_bytes: int,
        ) -> Iterator[tuple[NEOVisionModel, torch.device]]:
            cancel()

            handle = context.models.load(identifier, SubModelType.VisionEncoder)

            # Conversation caches occupy the main model's device,
            # not a separate CPU-only vision encoder's device.
            reservation = remaining_workspace(live_bytes) if handle.compute_device == device else workspace

            with handle.model_on_device(
                working_mem_bytes=reservation,
            ) as (_, tower):
                if not isinstance(tower, NEOVisionModel):
                    raise ValueError("Expected a SenseNova understanding vision tower.")

                cancel()
                yield tower, handle.compute_device

        cancel()

        with main_handle.model_on_device(
            working_mem_bytes=initial_reservation,
        ) as (_, model):
            cancel()

            pixels = generate_self_corrected_image(
                model,
                language_context,
                vision_context,
                tokenizer,
                prompt,
                width=width,
                height=height,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                device=device,
                timestep_shift=timestep_shift,
                max_images=max_images,
                max_new_tokens=max_new_tokens,
                step_callback=step_callback,
                check_cancel=check_cancel,
            ).cpu()

        cancel()

        return pixels
