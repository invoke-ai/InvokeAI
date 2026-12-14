"""Stream a Transformers generation on its own thread, which may outlive its consumer."""

import queue
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, ExitStack, nullcontext
from functools import wraps
from typing import Any

import torch
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.util import device_pool
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger

ProgressCallback = Callable[[int, int], None]

# Re-encoding all the output on each chunk costs O(n²). Always report the exact count at the end.
PROGRESS_EMIT_INTERVAL = 0.1
CANCEL_POLL_INTERVAL = 0.1


def release_generation_on_error[**P, R](run: Callable[P, R]) -> Callable[P, R]:
    """Decorate the handle owner so retained errors keep line information without pinning its model or inputs."""

    @wraps(run)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return run(*args, **kwargs)
        except BaseException as error:
            traceback.clear_frames(error.__traceback__)
            raise

    return wrapped


class _StopGeneration(StoppingCriteria):
    def __init__(self):
        self.requested = threading.Event()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        return self.requested.is_set()


def stream_generation(
    model: PreTrainedModel | LoadedModelWithoutConfig,
    *,
    device: torch.device,
    prepare_inputs: Callable[[PreTrainedModel], Mapping[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    streamer: TextIteratorStreamer,
    max_new_tokens: int,
    timeout: float,
    label: str,
    progress_callback: ProgressCallback | None,
    is_canceled: Callable[[], bool] | None,
    worker_resources: ExitStack | None,
    **kwargs: Any,
) -> str:
    session_device = TorchDevice.get_session_device()
    stop = _StopGeneration()
    errors: list[BaseException] = []
    model_ready = threading.Event()
    logger = InvokeAILogger.get_logger(__name__)
    model_name = model.key if isinstance(model, LoadedModelWithoutConfig) else type(model).__name__
    progress_token = object()
    caller_canceled = False

    # Retained tracebacks keep closures even after frame clearing. Pass both owners of the model as arguments.
    def generate(
        prepare: Callable[[PreTrainedModel], Mapping[str, Any]],
        model_context: AbstractContextManager[tuple[Any, Any]],
    ) -> None:
        try:
            with resources, torch.no_grad():
                # Computing on a device does not make an unborrowed API request its session owner.
                if session_device is not None:
                    TorchDevice.set_session_device(session_device)
                device_pool.set_torch_current_device(device)
                _, active = resources.enter_context(model_context)
                model_ready.set()
                if stop.requested.is_set():
                    return
                inputs = prepare(active)
                if not stop.requested.is_set():
                    active.generate(
                        **inputs,
                        streamer=streamer,
                        max_new_tokens=max_new_tokens,
                        stopping_criteria=StoppingCriteriaList([stop]),
                        **kwargs,
                    )
        except BaseException as error:
            if stop.requested.is_set():
                return
            errors.append(error)
            if not model_ready.is_set():
                model_ready.set()
            # Failures do not send the stream terminator. Avoid decoding a failed token again.
            streamer.on_finalized_text("", stream_end=True)

    def check_canceled() -> None:
        if is_canceled is not None and is_canceled():
            raise CanceledException

    def emit_progress() -> None:
        if progress_callback is not None and chunks:
            count = len(tokenizer.encode("".join(chunks), add_special_tokens=False))
            progress_callback(min(count, max_new_tokens), max_new_tokens)

    resources = worker_resources.pop_all() if worker_resources is not None else ExitStack()
    try:
        if isinstance(model, LoadedModelWithoutConfig):
            model_context = model.model_for_generation(
                resources,
                timeout=timeout,
                check_canceled=check_canceled,
                poll_interval=CANCEL_POLL_INTERVAL,
                progress_token=progress_token,
                owner=label,
            )
        else:
            check_canceled()
            model_context = nullcontext((None, model))
        device = TorchDevice.normalize(device)
        if is_canceled is not None:
            streamer.timeout = min(timeout, CANCEL_POLL_INTERVAL)
        thread = threading.Thread(target=generate, args=(prepare_inputs, model_context), daemon=True)
        thread.start()
    except BaseException:
        resources.close()
        raise

    chunks: list[str] = []
    last_emit = 0.0
    try:
        placement_poll_interval = min(CANCEL_POLL_INTERVAL, timeout / 2)
        while not model_ready.wait(placement_poll_interval):
            check_canceled()
            if isinstance(model, LoadedModelWithoutConfig):
                model.report_generation_progress(progress_token)
        check_canceled()
        if isinstance(model, LoadedModelWithoutConfig):
            model.report_generation_progress(progress_token)
        iterator = iter(streamer)
        deadline = time.monotonic() + timeout
        while True:
            check_canceled()
            try:
                chunk = next(iterator)
            except StopIteration:
                break
            except queue.Empty as error:
                if errors:
                    raise errors.pop() from error
                check_canceled()
                if time.monotonic() < deadline:
                    continue
                raise RuntimeError(f"{label} generation stalled (no output for {timeout}s)") from error
            if isinstance(model, LoadedModelWithoutConfig):
                model.report_generation_progress(progress_token)
            if chunk:
                chunks.append(chunk)
                now = time.monotonic()
                if progress_callback is not None and now - last_emit >= PROGRESS_EMIT_INTERVAL:
                    emit_progress()
                    last_emit = now
            deadline = time.monotonic() + timeout

        emit_progress()
        # Transformers can send the end marker before generate() returns.
        deadline = time.monotonic() + timeout
        while thread.is_alive():
            check_canceled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"{label} generation stalled after the final token")
            thread.join(min(remaining, CANCEL_POLL_INTERVAL) if is_canceled is not None else remaining)
        if errors:
            raise errors.pop()
        check_canceled()
        return "".join(chunks).strip()
    except CanceledException:
        caller_canceled = True
        raise
    finally:
        stop.requested.set()
        if thread.is_alive():
            message = "Generation worker for %s (%s) on %s outlived its caller"
            if caller_canceled:
                logger.debug(message + " after cancellation", model_name, label, device)
            else:
                logger.warning(message, model_name, label, device)
