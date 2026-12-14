"""The request may finish before transformers.generate() releases the model."""

import gc
import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers import BatchFeature

from invokeai.app.api.routers import utilities
from invokeai.app.invocations import llava_onevision_vllm, text_llm
from invokeai.app.invocations.flux3 import flux3_prompt_upsampler
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import ModelsInterface
from invokeai.backend import llava_onevision_pipeline, streaming_generation, text_llm_pipeline
from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, ModelCache
from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
from invokeai.backend.model_manager.taxonomy import ModelType
from invokeai.backend.util import device_pool
from invokeai.backend.util.device_pool import GENERATION_DEVICE_POOL
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from tests.fixtures.device_pool import GPU0, GPU1, two_gpu_pool

pytestmark = pytest.mark.timeout(120)


class _Processor:
    chat_template = "prompt"

    def __init__(self):
        self.tokenizer = self

    def apply_chat_template(self, *args, **kwargs):
        return "prompt"

    def __call__(self, *args, **kwargs):
        return BatchFeature({"input_ids": torch.tensor([[1]])})

    def encode(self, *args, **kwargs):
        return [1]


class _Model(torch.nn.Linear):
    dtype = torch.float32

    def __init__(self):
        super().__init__(2, 2)
        self.release = threading.Event()
        self.started = threading.Event()
        self.worker = None
        self.mode = "healthy"

    def generate(self, streamer, **kwargs):
        self.worker = threading.current_thread()
        self.device_seen = TorchDevice.get_session_device()
        self.criteria = kwargs.get("stopping_criteria")
        self.started.set()
        if self.mode == "healthy":
            streamer.on_finalized_text("ok", stream_end=True)
            return
        if self.mode == "error":
            raise ValueError("generate failed")
        if self.mode == "partial_error":
            streamer.on_finalized_text("partial")
            raise ValueError("generation failed after output")
        if self.mode == "callback":
            streamer.on_finalized_text("a ")
        if self.mode == "progress":
            while not self.release.wait(0.01):
                streamer.on_finalized_text("a")
            streamer.on_finalized_text("ok", stream_end=True)
            return
        if self.mode == "after_end":
            streamer.end()
        assert self.release.wait(5), "caller failed to return while generate was blocked"

    def finish(self):
        self.release.set()
        if self.worker:
            self.worker.join(5)
            assert not self.worker.is_alive()


def _load(cache, key="model"):
    record, claim = cache.get_with_first_use_claim(key)
    return LoadedModelWithoutConfig(record, cache, claim)


def _signal_generation_wait(record, *, after_acquire=False):
    waiting = threading.Event()
    original_lock = record._generation_lock

    class SignalingLock:
        def acquire(self, timeout=-1):
            if not after_acquire:
                waiting.set()
            acquired = original_lock.acquire(timeout=timeout)
            if after_acquire and acquired:
                waiting.set()
            return acquired

        def release(self):
            original_lock.release()

    record._generation_lock = SignalingLock()
    return waiting


def _leave_stream_worker_running(cache, model):
    loaded = _load(cache)
    model.mode = "timeout"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 0.05)
        with pytest.raises(RuntimeError, match="generation stalled"):
            text_llm_pipeline.TextLLMPipeline(loaded, _Processor()).run("prompt")
    assert model.worker.is_alive()


@pytest.mark.parametrize("generation", [ModelType.TextLLM], indirect=True)
def test_readiness_progress_is_reported_before_generation_starts(generation, monkeypatch):
    _, record, model, _, run, _ = generation
    progress_reported = threading.Event()
    original_report = record.report_generation_progress
    original_generate = model.generate

    def report_progress(token):
        original_report(token)
        progress_reported.set()

    def generate_after_progress(streamer, **kwargs):
        assert progress_reported.wait(5), "generation started without a readiness progress report"
        return original_generate(streamer, **kwargs)

    monkeypatch.setattr(record, "report_generation_progress", report_progress)
    monkeypatch.setattr(model, "generate", generate_after_progress)
    monkeypatch.setattr(streaming_generation, "CANCEL_POLL_INTERVAL", 60)

    assert run() == "ok"


@pytest.fixture(params=[ModelType.TextLLM, ModelType.LlavaOnevision])
def generation(request, monkeypatch, tmp_path):
    """Exercise the actual utility callers, streamers and CPU cache. Only the external model and GPU pins are fake."""
    cache = ModelCache(
        ram_budget=RamBudget(max_bytes=2**30, shared_store=None),
        shared_cpu_weights=None,
        execution_device="cpu",
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        max_ram_cache_size_gb=1,
    )
    model = _Model()
    cache.put("model", model)
    record = cache.get("model")
    services = MagicMock()
    services.model_manager.store.get_model.return_value = SimpleNamespace(
        type=request.param, name="model", path=str(tmp_path)
    )
    services.model_manager.load.load_model.side_effect = lambda *a, **kw: _load(cache)
    monkeypatch.setattr(utilities.ApiDependencies, "invoker", SimpleNamespace(services=services), raising=False)
    if request.param is ModelType.TextLLM:
        monkeypatch.setattr(utilities, "load_text_llm_tokenizer_and_processor", lambda *a, **kw: (_Processor(), None))

        def run():
            return utilities._run_expand_prompt("prompt", "model", 4, None, 1, "task", "user")[0]
    else:
        monkeypatch.setattr(utilities, "load_llava_processor", lambda *a, **kw: _Processor())
        monkeypatch.setattr(utilities, "LlavaOnevisionProcessor", _Processor)
        monkeypatch.setattr(llava_onevision_pipeline, "LlavaOnevisionForConditionalGeneration", _Model)

        def run():
            return utilities._run_image_to_prompt("image", "model", "prompt", "task", "user")

    with two_gpu_pool(busy=(GPU0,)):
        # Cache clears collect cycles. Restrict the walk to the objects this test creates.
        gc.freeze()
        try:
            yield cache, record, model, services.events, run, request.param
        finally:
            gc.unfreeze()
            model.finish()
            cache.shutdown()


@pytest.mark.parametrize("mode", ["callback", "timeout", "after_end"])
def test_early_return_keeps_cache_and_loan_until_generation_exits(generation, mode, monkeypatch):
    cache, record, model, events, run, model_type = generation
    model.mode = mode
    # An exception from the callback is not a timeout from the queue.
    callback_error = queue.Empty("progress failed")

    def progress(**kwargs):
        if kwargs["phase"] == "generating":
            raise callback_error

    events.emit_llm_task_progress.side_effect = progress
    with monkeypatch.context() as patch:
        if mode != "callback":
            patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 0.2)
            patch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 0.2)
        with pytest.raises(queue.Empty if mode == "callback" else RuntimeError) as caught:
            run()
    if mode == "callback":
        assert caught.value is callback_error
    else:
        assert "generation stalled" in str(caught.value)
    assert record.is_locked
    assert cache.clear_unlocked().models_cleared == 0
    assert model.worker.is_alive()
    assert model.device_seen == GPU1
    assert TorchDevice.get_session_device() is None
    assert GENERATION_DEVICE_POOL.is_lent_off_queue(GPU1)
    assert model.criteria(torch.tensor([[1]]), None).item()
    with monkeypatch.context() as patch:
        patch.setattr(_Processor, "__call__", lambda *a, **kw: pytest.fail("prepared inputs before admission"))
        patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 0.05)
        patch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 0.05)
        expected_holder = "Text LLM" if model_type is ModelType.TextLLM else "LLaVA OneVision image-to-prompt"
        with pytest.raises(RuntimeError, match=f"holder: {expected_holder}"):
            run()
    assert cache.lock(record, None)
    cache.unlock(record)
    loaded = _load(cache)
    with loaded.model_in_ram() as active:
        assert active is model
    with loaded.model_on_device() as (_, active):
        assert active is model
    model.finish()
    assert not GENERATION_DEVICE_POOL.is_lent(GPU1)
    assert cache.locks_held() == 0
    events.emit_llm_task_progress.side_effect = None
    model.mode = "healthy"
    assert run() == "ok"
    assert cache.clear_unlocked().models_cleared == 1


def test_generation_retry_waits_for_the_previous_worker(generation, monkeypatch):
    _, record, model, _, run, _ = generation
    model.mode = "timeout"
    with monkeypatch.context() as patch:
        patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 0.1)
        patch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 0.1)
        with pytest.raises(RuntimeError, match="generation stalled"):
            run()
        patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 5)
        patch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 5)
        model.mode = "healthy"
        waiting = _signal_generation_wait(record)
        result = []
        retry = threading.Thread(target=lambda: result.append(run()))
        retry.start()
        assert waiting.wait(30)
        assert retry.is_alive()
        model.release.set()
        retry.join(30)
        assert not retry.is_alive()
        assert result == ["ok"]


def test_generation_wait_follows_holder_output_past_its_timeout(generation, monkeypatch):
    cache, record, model, _, run, _ = generation
    model.mode = "progress"
    results = []
    errors = []

    def run_and_capture():
        try:
            results.append(run())
        except BaseException as error:
            errors.append(error)

    with monkeypatch.context() as patch:
        patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 1)
        patch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 1)
        holder = threading.Thread(target=run_and_capture)
        holder.start()
        waiter = None
        try:
            assert model.started.wait(30)
            waiting = _signal_generation_wait(record)
            waiter = threading.Thread(target=run_and_capture)
            waiter.start()
            assert waiting.wait(30)
            waiter.join(2)
            assert waiter.is_alive()
        finally:
            model.release.set()
            holder.join(30)
            if waiter is not None and waiter.ident is not None:
                waiter.join(30)

    assert not holder.is_alive()
    assert waiter is not None
    assert not waiter.is_alive()
    assert not errors
    assert len(results) == 2
    assert cache.locks_held() == 0


@pytest.mark.parametrize("outcome", ["success", "cancel"])
@pytest.mark.parametrize("generation", [ModelType.TextLLM], indirect=True)
def test_flux3_waits_for_the_streaming_turn_on_the_same_record(generation, monkeypatch, outcome):
    cache, record, model, _, _, _ = generation
    _leave_stream_worker_running(cache, model)
    upsampler = _load(cache)
    if outcome == "cancel":
        assert cache.drop_model("model") == 0
        assert record.is_stale
    waiting = _signal_generation_wait(record)
    canceled = threading.Event()
    offloads, calls = [], []
    context = MagicMock()
    context.models.get_config.return_value = SimpleNamespace(type=ModelType.TextLLM, name="model", supports_images=True)
    context.models.load.return_value = upsampler
    context.models._services.model_manager.load.ram_cache.offload_model_from_vram.side_effect = offloads.append
    context.models.offload_from_vram = lambda identifier: ModelsInterface.offload_from_vram(context.models, identifier)
    context.util.is_canceled.side_effect = canceled.is_set
    monkeypatch.setattr(
        flux3_prompt_upsampler, "load_text_llm_tokenizer_and_processor", lambda *a, **kw: (None, object())
    )
    monkeypatch.setattr(
        flux3_prompt_upsampler,
        "upsample_flux3_prompt",
        lambda active, *args, **kwargs: calls.append(active) or "upscaled caption",
    )
    node = flux3_prompt_upsampler.Flux3PromptUpsamplerInvocation(
        id="upsampler",
        upsampler_model=ModelIdentifierField(key="model", hash="x", name="model", base="any", type=ModelType.TextLLM),
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(node.invoke, context)
        try:
            assert waiting.wait(30)
            if outcome == "cancel":
                with MODEL_LOAD_LOCK.write_lock():
                    canceled.set()
                    with pytest.raises(CanceledException):
                        future.result(timeout=2)
                    assert calls == []
                    assert offloads == []
                    assert record.is_locked
            else:
                with pytest.raises(TimeoutError):
                    future.result(timeout=0.05)
                assert calls == []
                model.release.set()
                assert future.result(timeout=30).value == "upscaled caption"
                assert calls == [model]
                assert offloads == ["model"]
                assert not record.is_locked
        finally:
            model.finish()
    assert cache.locks_held() == 0
    if outcome == "cancel":
        assert cache._cached_models.get("model") is None


@pytest.mark.parametrize("emit_progress", [True, False], ids=["tokens-keep-waiter-alive", "silent-holder-times-out"])
@pytest.mark.parametrize("generation", [ModelType.TextLLM], indirect=True)
def test_flux3_waiter_deadline_tracks_placement_and_tokens(generation, monkeypatch, emit_progress):
    cache, record, model, _, run, _ = generation
    upsampler = _load(cache)
    started, release = threading.Event(), threading.Event()
    placement_started, finish_placement = threading.Event(), threading.Event()
    original_cache_lock = cache.lock

    def slow_cache_lock(*args, **kwargs):
        placement_started.set()
        assert finish_placement.wait(5)
        return original_cache_lock(*args, **kwargs)

    monkeypatch.setattr(cache, "lock", slow_cache_lock)
    results, errors = [], []
    context = MagicMock()
    context.models.get_config.return_value = SimpleNamespace(type=ModelType.TextLLM, name="model", supports_images=True)
    context.models.load.return_value = upsampler
    context.util.is_canceled.return_value = False

    def upsample(active, *args, on_generation_progress, **kwargs):
        started.set()
        if emit_progress:
            while not release.wait(0.01):
                on_generation_progress()
        else:
            assert release.wait(5)
        return "upscaled caption"

    monkeypatch.setattr(
        flux3_prompt_upsampler, "load_text_llm_tokenizer_and_processor", lambda *a, **kw: (None, object())
    )
    monkeypatch.setattr(flux3_prompt_upsampler, "upsample_flux3_prompt", upsample)
    node = flux3_prompt_upsampler.Flux3PromptUpsamplerInvocation(
        id="upsampler",
        upsampler_model=ModelIdentifierField(key="model", hash="x", name="model", base="any", type=ModelType.TextLLM),
    )

    def call(function):
        try:
            results.append(function())
        except BaseException as error:
            errors.append(error)

    with monkeypatch.context() as patch:
        patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 1)
        patch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 1)
        patch.setattr(flux3_prompt_upsampler, "STREAM_TIMEOUT", 1)
        holder = threading.Thread(target=call, args=(lambda: node.invoke(context).value,))
        holder.start()
        waiter = None
        try:
            assert placement_started.wait(30)
            waiting = _signal_generation_wait(record)
            waiter = threading.Thread(target=call, args=(run,))
            waiter.start()
            assert waiting.wait(30)
            waiter.join(2)
            assert waiter.is_alive()
            finish_placement.set()
            assert started.wait(30)
            waiter.join(2)
            if emit_progress:
                assert waiter.is_alive()
            else:
                assert not waiter.is_alive()
                assert len(errors) == 1
                assert isinstance(errors[0], RuntimeError)
                assert "holder: FLUX.3 prompt upsampler" in str(errors[0])
        finally:
            finish_placement.set()
            release.set()
            holder.join(30)
            if waiter is not None and waiter.ident is not None:
                waiter.join(30)

    assert not holder.is_alive()
    assert waiter is not None
    assert not waiter.is_alive()
    assert "upscaled caption" in results
    if emit_progress:
        assert not errors
        assert "ok" in results
    else:
        assert len(errors) == 1
        assert "ok" not in results
    assert cache.locks_held() == 0


@pytest.mark.parametrize("generation", [ModelType.TextLLM], indirect=True)
def test_flux3_placement_failure_releases_generation_turn(generation, monkeypatch):
    cache, _, _, _, _, _ = generation
    loaded = _load(cache)

    def fail_placement(*args, **kwargs):
        raise RuntimeError("placement failed")

    with monkeypatch.context() as patch:
        patch.setattr(cache, "lock", fail_placement)
        with ExitStack() as resources:
            with pytest.raises(RuntimeError, match="placement failed"):
                with loaded.model_for_generation(
                    resources,
                    timeout=1,
                    check_canceled=lambda: None,
                    poll_interval=0.01,
                    progress_token=object(),
                    owner="FLUX.3 prompt upsampler",
                    synchronous_placement=True,
                ):
                    pytest.fail("placement must fail before entering the model")

    retry = _load(cache)
    retry_deadline = time.monotonic() + 3

    def retry_check_canceled():
        if time.monotonic() >= retry_deadline:
            raise AssertionError("failed placement leaked its generation turn")

    with ExitStack() as resources:
        with retry.model_for_generation(
            resources,
            timeout=1,
            check_canceled=retry_check_canceled,
            poll_interval=0.01,
            progress_token=object(),
            owner="retry",
        ):
            pass
    assert cache.locks_held() == 0


def test_cancellation_immediately_after_generation_turn_acquisition_releases_it(generation):
    cache, record, _, _, _, _ = generation
    loaded = _load(cache)
    acquired = _signal_generation_wait(record, after_acquire=True)

    def cancel_after_acquisition():
        if acquired.is_set():
            raise CanceledException

    with ExitStack() as resources:
        with pytest.raises(CanceledException):
            loaded.model_for_generation(
                resources,
                timeout=1,
                check_canceled=cancel_after_acquisition,
                poll_interval=0.01,
                progress_token=object(),
                owner="canceled holder",
            )
    retry = _load(cache)
    retry_token = object()
    with ExitStack() as resources:
        with retry.model_for_generation(
            resources,
            timeout=1,
            check_canceled=lambda: None,
            poll_interval=0.01,
            progress_token=retry_token,
            owner="retry",
        ):
            pass


def test_late_progress_from_a_previous_turn_does_not_extend_the_next_wait(generation):
    cache, record, _, _, _, _ = generation
    previous = _load(cache)
    old_token = object()
    with ExitStack() as resources:
        with previous.model_for_generation(
            resources,
            timeout=1,
            check_canceled=lambda: None,
            poll_interval=0.01,
            progress_token=old_token,
            owner="previous test holder",
        ):
            pass

    current = _load(cache)
    current_token = object()
    started = time.monotonic()
    with ExitStack() as resources:
        with current.model_for_generation(
            resources,
            timeout=1,
            check_canceled=lambda: None,
            poll_interval=0.01,
            progress_token=current_token,
            owner="current test holder",
        ):
            with pytest.raises(RuntimeError, match="not owned"):
                record.release_generation_turn(old_token)
            with pytest.raises(ValueError, match="cannot be None"):
                record.acquire_generation_turn(
                    None,
                    "invalid waiter",
                    timeout=1,
                    poll_interval=0.01,
                    check_canceled=lambda: None,
                )

            def report_stale_progress():
                if time.monotonic() - started > 1:
                    raise AssertionError("stale progress failed to expire the current wait")
                previous.report_generation_progress(old_token)

            with ExitStack() as waiter:
                with pytest.raises(RuntimeError, match="without progress"):
                    _load(cache).model_for_generation(
                        waiter,
                        timeout=0.05,
                        check_canceled=report_stale_progress,
                        poll_interval=0.01,
                        progress_token=object(),
                        owner="test waiter",
                    )
    assert cache.locks_held() == 0


def test_generation_wait_for_model_placement_is_outside_output_timeout(generation, monkeypatch):
    cache, record, model, _, run, _ = generation
    entered = threading.Event()
    release = threading.Event()
    original_lock = cache.lock

    def slow_lock(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original_lock(*args, **kwargs)

    monkeypatch.setattr(cache, "lock", slow_lock)

    model.mode = "healthy"
    results, errors = [], []

    def run_and_capture():
        try:
            results.append(run())
        except BaseException as error:
            errors.append(error)

    with monkeypatch.context() as patch:
        patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 1)
        patch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 1)
        holder = threading.Thread(target=run_and_capture)
        holder.start()
        waiter = None
        try:
            assert entered.wait(30)
            waiting = _signal_generation_wait(record)
            waiter = threading.Thread(target=run_and_capture)
            waiter.start()
            assert waiting.wait(30)
            waiter.join(2)
            assert waiter.is_alive()
        finally:
            release.set()
            holder.join(30)
            if waiter is not None and waiter.ident is not None:
                waiter.join(30)

    assert not holder.is_alive()
    assert waiter is not None and not waiter.is_alive()
    assert not errors
    assert results == ["ok", "ok"]
    assert cache.locks_held() == 0


def test_generation_wait_is_cancellable(generation, monkeypatch):
    cache, record, model, _, _, model_type = generation
    loaded = _load(cache)
    model.mode = "timeout"
    with monkeypatch.context() as patch:
        patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 0.1)
        patch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 0.1)

        def pipeline_run(is_canceled=None):
            if model_type is ModelType.LlavaOnevision:
                return llava_onevision_pipeline.LlavaOnevisionPipeline(loaded, _Processor()).run(
                    "prompt", [], torch.device("cpu"), torch.float32, is_canceled=is_canceled
                )
            return text_llm_pipeline.TextLLMPipeline(loaded, _Processor()).run("prompt", is_canceled=is_canceled)

        with pytest.raises(RuntimeError, match="generation stalled"):
            pipeline_run()
        patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 30)
        patch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 30)
        canceled = threading.Event()
        waiting = _signal_generation_wait(record)
        result = []

        def retry():
            try:
                pipeline_run(is_canceled=canceled.is_set)
            except BaseException as error:
                result.append(error)

        waiter = threading.Thread(target=retry)
        waiter.start()
        assert waiting.wait(30)
        canceled.set()
        waiter.join(30)
        assert not waiter.is_alive()
        assert len(result) == 1 and isinstance(result[0], CanceledException)
    model.finish()


def test_early_return_warns_when_worker_outlives_caller(generation, monkeypatch, caplog):
    _, _, model, _, run, _ = generation
    model.mode = "timeout"
    with monkeypatch.context() as patch:
        patch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 0.05)
        patch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 0.05)
        with pytest.raises(RuntimeError, match="generation stalled"):
            run()
    assert "for model (" in caplog.text and "on cpu outlived its caller" in caplog.text
    assert "after cancellation" not in caplog.text


def test_generation_failure_releases_model_and_borrow(generation):
    cache, _, model, _, run, _ = generation
    model.mode = "error"
    with pytest.raises(ValueError, match="generate failed"):
        run()
    assert cache.locks_held() == 0
    assert not GENERATION_DEVICE_POOL.is_lent(GPU1)
    assert not model.worker.is_alive()
    assert cache.clear_unlocked().models_cleared == 1


def test_generation_error_after_buffered_output_is_propagated(generation):
    cache, _, model, _, run, _ = generation
    model.mode = "partial_error"
    with pytest.raises(ValueError, match="generation failed after output"):
        run()
    assert cache.locks_held() == 0
    assert not GENERATION_DEVICE_POOL.is_lent(GPU1)
    assert not model.worker.is_alive()
    assert cache.clear_unlocked().models_cleared == 1


def test_failed_thread_start_releases_claim_and_borrow(generation, monkeypatch):
    cache, _, _, _, run, _ = generation

    def no_threads(self):
        assert cache.drop_model("model") == 0
        raise RuntimeError("thread limit")

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", no_threads)
        with pytest.raises(RuntimeError, match="thread limit") as retained:
            run()
    assert retained.value.__traceback__ is not None
    assert not GENERATION_DEVICE_POOL.is_lent(GPU1)
    assert TorchDevice.get_session_device() is None
    assert cache._ram_budget.total_in_use() == 0


def test_invocation_cancellation_stops_a_silent_worker_and_keeps_its_model(generation, monkeypatch, caplog):
    logger = InvokeAILogger.get_logger("invokeai.backend.streaming_generation")
    caplog.set_level(logging.DEBUG, logger=logger.name)
    cache, record, model, _, _, model_type = generation
    model.mode = "timeout"
    context = MagicMock()
    context.models.load.return_value = _load(cache)
    context.util.is_canceled.side_effect = model.started.is_set
    identifier = ModelIdentifierField(key="model", hash="x", name="model", base="any", type=model_type)
    if model_type is ModelType.TextLLM:
        monkeypatch.setattr(text_llm, "load_text_llm_tokenizer_and_processor", lambda *a, **kw: (_Processor(), None))
        node = text_llm.TextLLMInvocation(text_llm_model=identifier)
    else:
        monkeypatch.setattr(llava_onevision_vllm, "load_llava_processor", lambda *a, **kw: _Processor())
        monkeypatch.setattr(llava_onevision_vllm, "LlavaOnevisionProcessor", _Processor)
        context.models.get_config.return_value = identifier
        node = llava_onevision_vllm.LlavaOnevisionVllmInvocation(vllm_model=identifier)
    with pytest.raises(CanceledException):
        node.invoke(context)
    assert "outlived its caller after cancellation" in caplog.text
    assert not any(
        record.levelno >= logging.WARNING and "Generation worker" in record.message for record in caplog.records
    )
    assert record.is_locked
    assert model.criteria(torch.tensor([[1]]), None).item()
    assert cache.clear_unlocked().models_cleared == 0
    monkeypatch.setattr(text_llm_pipeline, "STREAM_TIMEOUT", 0.15)
    monkeypatch.setattr(llava_onevision_pipeline, "STREAM_TIMEOUT", 0.15)
    cache.put("other", _Model())
    other = _load(cache, "other")
    if model_type is ModelType.LlavaOnevision:
        monkeypatch.setattr(llava_onevision_pipeline, "LlavaOnevisionForConditionalGeneration", _Model)
        assert (
            llava_onevision_pipeline.LlavaOnevisionPipeline(other, _Processor()).run(
                "prompt", [], torch.device("cpu"), torch.float32
            )
            == "ok"
        )
    else:
        assert text_llm_pipeline.TextLLMPipeline(other, _Processor()).run("prompt") == "ok"
    model.finish()
    assert cache.locks_held() == 0
    assert cache.clear_unlocked().models_cleared == 2


def test_worker_pin_failure_releases_the_unentered_model_context(generation, monkeypatch):
    cache, record, model, _, run, _ = generation
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda device: True)
    caller = threading.current_thread()
    set_device = device_pool.set_torch_current_device

    def fail_worker_pin(device):
        if threading.current_thread() is not caller:
            raise RuntimeError("worker pin failed")
        set_device(device)

    monkeypatch.setattr(device_pool, "set_torch_current_device", fail_worker_pin)
    with pytest.raises(RuntimeError, match="worker pin failed") as retained:
        run()
    assert retained.value.__traceback__ is not None
    assert not model.started.is_set()
    assert not record.live_handles
    assert not GENERATION_DEVICE_POOL.is_lent(GPU1)
    assert cache.clear_unlocked().models_cleared == 1


def test_retained_preparation_error_does_not_protect_weights(generation, monkeypatch):
    cache, record, model, _, run, _ = generation
    seen = []
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda device: True)

    def fail_template(*args, **kwargs):
        seen.append(record.is_locked)
        raise ValueError("template failed")

    monkeypatch.setattr(_Processor, "apply_chat_template", fail_template)
    with pytest.raises(ValueError, match="template failed") as retained:
        run()
    assert retained.value.__traceback__ is not None
    assert not model.started.is_set()
    assert not record.live_handles
    assert cache.drop_model("model") == 1
    assert seen == [True]


def test_inputs_move_under_the_model_lock_on_the_worker(generation, monkeypatch):
    cache, record, model, _, run, kind = generation
    placements = []
    transfer = BatchFeature.to

    def record_transfer(self, *args, **kwargs):
        placements.append((threading.current_thread(), record.is_locked, kwargs.get("dtype")))
        return transfer(self, *args, **kwargs)

    monkeypatch.setattr(BatchFeature, "to", record_transfer)
    assert run() == "ok"
    assert placements == [(model.worker, True, torch.float32 if kind is ModelType.LlavaOnevision else None)]


def test_replaced_pool_keeps_the_new_session_when_a_late_worker_exits(generation):
    _, _, model, events, run, _ = generation
    model.mode = "callback"

    def progress(**kwargs):
        if kwargs["phase"] == "generating":
            raise CanceledException

    events.emit_llm_task_progress.side_effect = progress
    with pytest.raises(CanceledException):
        run()
    GENERATION_DEVICE_POOL.set_generation_devices([GPU1])
    GENERATION_DEVICE_POOL.acquire_session(GPU1)
    model.finish()
    assert GENERATION_DEVICE_POOL.any_other_device_busy(None)
    GENERATION_DEVICE_POOL.release_session(GPU1)


@pytest.mark.parametrize(("device", "expected_device"), [(torch.device("cuda"), GPU1), (GPU0, GPU0)])
def test_unborrowed_worker_does_not_claim_the_busy_device(monkeypatch, device, expected_device):
    caller = threading.current_thread()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1 if threading.current_thread() is caller else 0)
    with two_gpu_pool() as pins:
        GENERATION_DEVICE_POOL.set_generation_devices([GPU0])
        GENERATION_DEVICE_POOL.acquire_session(GPU0)
        model = _Model()
        seen = []

        def prepare(self, *args, **kwargs):
            seen.append((TorchDevice.runs_session_on(GPU0), TorchDevice._another_generation_device_busy()))
            return self

        monkeypatch.setattr(BatchFeature, "to", prepare)
        assert text_llm_pipeline.TextLLMPipeline(model, _Processor()).run("prompt", device=device) == "ok"
        assert model.device_seen is None
        assert pins == [expected_device]
        assert seen == [(False, True)]


@pytest.mark.parametrize("failure", ["cancel", "placement"])
def test_never_locked_worker_claim_releases_shutdown_budget(generation, failure, monkeypatch):
    cache, record, _, _, _, kind = generation
    loaded = _load(cache)
    cache.shutdown()
    assert record.is_stale and cache._ram_budget.total_in_use()
    if failure == "placement":

        def refuse(*args, **kwargs):
            raise ValueError("placement failed")

        monkeypatch.setattr(cache, "lock", refuse)

    with pytest.raises(CanceledException if failure == "cancel" else ValueError):
        if kind is ModelType.LlavaOnevision:
            llava_onevision_pipeline.LlavaOnevisionPipeline(loaded, _Processor()).run(
                "prompt", [], torch.device("cpu"), torch.float32, is_canceled=lambda: failure == "cancel"
            )
        else:
            text_llm_pipeline.TextLLMPipeline(loaded, _Processor()).run(
                "prompt", is_canceled=lambda: failure == "cancel"
            )
    assert cache._ram_budget.total_in_use() == 0


@pytest.mark.parametrize("generation", [ModelType.LlavaOnevision], indirect=True)
def test_rejected_llava_model_does_not_keep_a_handle_in_the_error(generation, monkeypatch):
    cache, record, model, _, run, _ = generation
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda device: True)
    monkeypatch.setattr(llava_onevision_pipeline, "LlavaOnevisionForConditionalGeneration", torch.nn.Conv2d)
    with pytest.raises(TypeError, match="Expected LlavaOnevisionForConditionalGeneration") as retained:
        run()
    assert retained.value.__traceback__ is not None
    assert not model.started.is_set()
    assert not record.live_handles
    assert cache.clear_unlocked().models_cleared == 1
