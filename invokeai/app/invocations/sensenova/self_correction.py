"""Cache-backed SenseNova self-correction inference."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager

import torch
from torch import nn

from invokeai.app.invocations.model import LoRAField, ModelIdentifierField
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel
from invokeai.backend.sensenova.interleaved_sampling import (
    InterleavedPhase,
    generate_self_corrected_image,
    tokenize_interleaved_prefixes,
)
from invokeai.backend.sensenova.lora import apply_sensenova_loras
from invokeai.backend.sensenova.sampling import (
    validate_image_size,
    validate_vision_image_size,
)
from invokeai.backend.sensenova.working_memory import (
    estimate_interleaved_memory_plan,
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
    max_new_tokens: int = 2048,
    loras: list[LoRAField] | None = None,
    step_callback: Callable[[int, int, torch.Tensor], None] | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Run native self-correction through independently cached components."""

    def cancel() -> None:
        if check_cancel is not None:
            check_cancel()

    cancel()

    tokenizer_handle = context.models.load(identifier, SubModelType.Tokenizer)

    with tokenizer_handle.model_in_ram() as tokenizer:
        cancel()

        # Plan with the understanding component pinned, then release the
        # planning handle before acquiring any device residency.
        planning_handle = context.models.load(identifier, SubModelType.SenseNovaUnderstanding)
        device = planning_handle.compute_device
        with planning_handle.model_in_ram() as model:
            if not isinstance(model, NEOChatModel):
                raise ValueError("Expected a SenseNova NEO-unify model.")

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
            plan = estimate_interleaved_memory_plan(
                model,
                width=width,
                height=height,
                positive_tokens=positive_ids.shape[1],
                image_conditioned_tokens=(image_ids.shape[1] if image_ids is not None else 0),
                max_images=max_images,
                max_new_tokens=max_new_tokens,
                device=device,
            )
        del planning_handle, model, positive_ids, image_ids

        active_phase: InterleavedPhase | None = None
        active_head: nn.Module | None = None

        def phase_workspace(
            phase: InterleavedPhase, positive_length: int, image_length: int, remaining_text_tokens: int = 0
        ) -> int:
            if phase == "prefill":
                return plan.prefill_bytes
            if phase == "decode":
                return plan.decode_bytes_for_prefixes(positive_length, image_length, remaining_text_tokens)
            if phase == "denoise":
                return plan.denoise_bytes_for_prefixes(positive_length, image_length)
            return plan.feedback_bytes_for_prefixes(positive_length, image_length)

        @contextmanager
        def expert_context(
            phase: InterleavedPhase,
            live_bytes: int,
            positive_length: int,
            image_length: int,
            remaining_text_tokens: int,
        ) -> Iterator[NEOChatModel]:
            nonlocal active_phase, active_head
            cancel()
            if active_phase is not None:
                raise RuntimeError("SenseNova expert scopes must not overlap.")

            is_generation = phase == "denoise"
            kind = SubModelType.SenseNovaGeneration if is_generation else SubModelType.SenseNovaUnderstanding
            workspace = phase_workspace(phase, positive_length, image_length, remaining_text_tokens)
            reservation = max(0, workspace - live_bytes)

            with ExitStack() as stack:
                head: nn.Module | None = None
                if not is_generation:
                    # Admit the indivisible output projection before the expert.
                    # The cache counts its resident weights when admitting the expert,
                    # and a pinned head cannot be offloaded to make room for it.
                    head_handle = context.models.load(identifier, SubModelType.LanguageModelHead)
                    if head_handle.compute_device != device:
                        raise ValueError("SenseNova language head must use the main model device.")

                    _, loaded_head = stack.enter_context(head_handle.model_on_device(working_mem_bytes=reservation))
                    if not isinstance(loaded_head, nn.Module):
                        raise ValueError("Expected a SenseNova language output head.")
                    head = loaded_head
                    cancel()

                handle = context.models.load(identifier, kind)
                if handle.compute_device != device:
                    raise ValueError("SenseNova experts must use the same compute device.")

                cached_weights, expert = stack.enter_context(handle.model_on_device(working_mem_bytes=reservation))
                if not isinstance(expert, NEOChatModel):
                    raise ValueError("Expected a SenseNova NEO-unify expert.")

                if is_generation and loras:
                    stack.enter_context(
                        apply_sensenova_loras(
                            expert,
                            ((context.models.load(lora.lora), lora.weight) for lora in loras),
                            device=device,
                            cached_weights=cached_weights,
                            check_cancel=cancel,
                        )
                    )

                active_phase = phase
                active_head = head
                try:
                    cancel()
                    yield expert
                finally:
                    active_phase = None
                    active_head = None

        @contextmanager
        def language_context(_live_bytes: int) -> Iterator[nn.Module]:
            cancel()

            if active_phase is None or active_phase == "denoise" or active_head is None:
                raise RuntimeError("SenseNova language head requires an understanding phase.")

            # The enclosing expert scope owns both cache locks.
            yield active_head

        @contextmanager
        def vision_context(
            live_bytes: int, positive_length: int, image_length: int
        ) -> Iterator[tuple[NEOVisionModel, torch.device]]:
            cancel()

            handle = context.models.load(identifier, SubModelType.VisionEncoder)

            # Conversation caches occupy the main model's device,
            # not a separate CPU-only vision encoder's device.
            workspace = phase_workspace("feedback", positive_length, image_length)
            if active_phase is not None:
                raise RuntimeError("SenseNova vision encoding must not overlap expert scopes.")
            reservation = max(0, workspace - live_bytes) if handle.compute_device == device else workspace

            with handle.model_on_device(
                working_mem_bytes=reservation,
            ) as (_, tower):
                if not isinstance(tower, NEOVisionModel):
                    raise ValueError("Expected a SenseNova understanding vision tower.")

                cancel()
                yield tower, handle.compute_device

        cancel()

        pixels = generate_self_corrected_image(
            None,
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
            expert_context=expert_context,
        ).cpu()

        cancel()

        return pixels
