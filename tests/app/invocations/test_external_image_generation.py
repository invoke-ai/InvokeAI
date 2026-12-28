import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from invokeai.app.invocations import baseinvocation
from invokeai.app.invocations.external_image_generation import OpenAIImageGenerationInvocation
from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.primitives import ImageCollectionOutput
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGeneratedImage,
    ExternalGenerationResult,
)
from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.graph import Graph, GraphExecutionState
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK


def _build_model() -> ExternalApiModelConfig:
    return ExternalApiModelConfig(
        key="external_test",
        name="External Test",
        provider_id="openai",
        provider_model_id="gpt-image-1",
        capabilities=ExternalModelCapabilities(
            modes=["txt2img"],
            supports_reference_images=True,
            supports_seed=True,
        ),
    )


def _build_context(model_config: ExternalApiModelConfig, generated_image: Image.Image) -> MagicMock:
    context = MagicMock()
    context._skip_invocation_cache = False
    context.util.is_canceled.return_value = False
    context.models.get_config.return_value = model_config
    context.images.get_pil.return_value = generated_image
    context.images.save.return_value = SimpleNamespace(image_name="result.png")
    context._services.external_generation.generate.return_value = ExternalGenerationResult(
        images=[ExternalGeneratedImage(image=generated_image, seed=42)],
        provider_request_id="req-123",
        provider_metadata={"model": model_config.provider_model_id},
    )
    return context


def test_external_invocation_builds_request_and_outputs() -> None:
    model_config = _build_model()
    model_field = ModelIdentifierField.from_config(model_config)
    generated_image = Image.new("RGB", (16, 16), color="black")
    context = _build_context(model_config, generated_image)

    invocation = OpenAIImageGenerationInvocation(
        id="external_node",
        model=model_field,
        mode="txt2img",
        prompt="A prompt",
        seed=123,
        num_images=1,
        width=512,
        height=512,
        reference_images=[ImageField(image_name="ref.png")],
    )

    output = invocation.invoke(context)

    request = context._services.external_generation.generate.call_args[0][0]
    assert request.prompt == "A prompt"
    assert request.seed == 123
    assert len(request.reference_images) == 1
    assert output.collection[0].image_name == "result.png"


def test_provider_specific_external_invocation_rejects_wrong_provider() -> None:
    model_config = _build_model().model_copy(update={"provider_id": "gemini"})
    model_field = ModelIdentifierField.from_config(model_config)
    generated_image = Image.new("RGB", (16, 16), color="black")
    context = _build_context(model_config, generated_image)

    invocation = OpenAIImageGenerationInvocation(
        id="external_node",
        model=model_field,
        mode="txt2img",
        prompt="A prompt",
    )

    with pytest.raises(ValueError, match="does not match node provider"):
        invocation.invoke(context)


def test_external_graph_execution_state_runs_node() -> None:
    model_config = _build_model()
    model_field = ModelIdentifierField.from_config(model_config)
    generated_image = Image.new("RGB", (16, 16), color="black")
    context = _build_context(model_config, generated_image)

    invocation = OpenAIImageGenerationInvocation(
        id="external_node",
        model=model_field,
        mode="txt2img",
        prompt="A prompt",
    )

    graph = Graph()
    graph.add_node(invocation)

    session = GraphExecutionState(graph=graph)
    node = session.next()
    assert node is not None
    output = node.invoke(context)
    session.complete(node.id, output)

    assert session.results[node.id] == output


def test_external_invocation_cache_is_scoped_to_the_queueing_user_in_multiuser() -> None:
    from invokeai.app.invocations.baseinvocation import services_for_queue_user
    from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache

    model_config = _build_model()
    context = _build_context(model_config, Image.new("RGB", (16, 16), color="black"))
    context._data.queue_item.user_id = "alice"
    services = SimpleNamespace(
        configuration=SimpleNamespace(node_cache_size=5, multiuser=True),
        invocation_cache=MemoryInvocationCache(max_cache_size=5),
        intermediates=MagicMock(),
        logger=MagicMock(),
    )

    def run() -> None:
        OpenAIImageGenerationInvocation(
            id="external_node", model=ModelIdentifierField.from_config(model_config), mode="txt2img", prompt="p"
        ).invoke_internal_with_effects(
            context,
            services_for_queue_user(services, context._data.queue_item.user_id),  # type: ignore[arg-type]
        )

    generate = context._services.external_generation.generate
    run()
    run()  # alice again: a cache hit duplicates her images without calling the provider
    assert generate.call_count == 1

    context._data.queue_item.user_id = "bob"
    run()
    assert generate.call_count == 2


def test_external_invocation_cache_uses_current_model_revision() -> None:
    from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache

    model_config = _build_model()
    context = _build_context(model_config, Image.new("RGB", (16, 16), color="black"))
    cache = MemoryInvocationCache(max_cache_size=5)
    services = SimpleNamespace(
        configuration=SimpleNamespace(node_cache_size=5, multiuser=False),
        invocation_cache=cache,
        intermediates=MagicMock(),
        logger=MagicMock(),
    )

    def run() -> None:
        OpenAIImageGenerationInvocation(
            id="external_node", model=ModelIdentifierField.from_config(model_config), mode="txt2img", prompt="p"
        ).invoke_internal(context, services)  # type: ignore[arg-type]

    generate = context._services.external_generation.generate
    run()
    run()
    assert generate.call_count == 1

    cache.begin_update()
    cache.end_update(changed=True)
    run()

    assert generate.call_count == 2


@pytest.mark.parametrize(
    ("edit_order", "edit_changed"),
    [
        ("before-cache-read", False),
        ("before-cache-read", True),
        ("during-provider", False),
        ("during-provider", True),
    ],
    ids=["noop-before-read", "change-before-read", "noop-during-provider", "change-during-provider"],
)
@pytest.mark.parametrize("dispatch_with_effects", [False, True], ids=["direct", "session-dispatch"])
def test_paid_external_generation_preserves_cache_revision_across_model_edit(
    monkeypatch: pytest.MonkeyPatch, edit_order: str, edit_changed: bool, dispatch_with_effects: bool
) -> None:
    model_config = _build_model()
    context = _build_context(model_config, Image.new("RGB", (16, 16), color="black"))
    provider = context._services.external_generation
    cache = MemoryInvocationCache(max_cache_size=5)
    services = SimpleNamespace(
        configuration=SimpleNamespace(node_cache_size=5, multiuser=False),
        invocation_cache=cache,
        intermediates=MagicMock(),
        logger=MagicMock(),
        external_generation=provider,
    )
    context._services = services
    context._data.queue_item.user_id = "alice"
    context._data.queue_item.session_id = "session"
    invocation = OpenAIImageGenerationInvocation(
        id="external_node", model=ModelIdentifierField.from_config(model_config), mode="txt2img", prompt="p"
    )
    provider_entered = threading.Event()
    release_provider = threading.Event()

    def generate(_request) -> ExternalGenerationResult:
        if edit_order == "during-provider":
            provider_entered.set()
            assert release_provider.wait(timeout=3), "test did not release the fake provider"
        return provider.generate.return_value

    provider.generate.side_effect = generate

    def run() -> None:
        if dispatch_with_effects:
            invocation.invoke_internal_with_effects(context, services)
        else:
            invocation.invoke_internal(context, services)

    node_waiting = threading.Event()
    writer_ready = threading.Event()
    editor_finished = threading.Event()
    node_finished = threading.Event()
    results: list[BaseException | None] = []
    original_sleep = baseinvocation.sleep

    def observe_wait(seconds: float) -> None:
        node_waiting.set()
        original_sleep(seconds)

    monkeypatch.setattr(baseinvocation, "sleep", observe_wait)

    def edit_record() -> None:
        cache.begin_update()
        writer_ready.set()
        try:
            with MODEL_LOAD_LOCK.write_lock():
                pass
        finally:
            cache.end_update(changed=edit_changed)
            editor_finished.set()

    def run_node() -> None:
        try:
            run()
            results.append(None)
        except BaseException as error:
            results.append(error)
        finally:
            node_finished.set()

    editor = threading.Thread(target=edit_record, name="record-editor")
    node = threading.Thread(target=run_node, name="paid-node")
    if edit_order == "before-cache-read":
        run()
        assert provider.generate.call_count == 1
    try:
        if edit_order == "during-provider":
            node.start()
            assert provider_entered.wait(timeout=2), "paid node did not reach the fake provider"
        with MODEL_LOAD_LOCK.write_lock():
            editor.start()
            assert writer_ready.wait(timeout=2)
            with cache._settings:
                assert cache._settings.wait_for(lambda: cache._writers == 1, timeout=2)
            if edit_order == "before-cache-read":
                node.start()
            else:
                release_provider.set()
            assert node_waiting.wait(timeout=2), "paid node did not wait for its pending cache revision"
            assert not node_finished.is_set()
    finally:
        release_provider.set()
        if editor.ident is not None:
            editor.join(timeout=3)
        node.join(timeout=3)

    assert not editor.is_alive()
    assert not node.is_alive()
    assert editor_finished.is_set()
    assert results == [None]
    assert cache._revision == int(edit_changed)
    run()
    assert provider.generate.call_count == (2 if edit_changed else 1)


@pytest.mark.parametrize(
    ("use_cache", "node_cache_size", "runtime_disabled"),
    [(False, 5, False), (True, 0, False), (True, 5, True)],
    ids=["node-cache-disabled", "service-cache-disabled", "runtime-cache-disabled"],
)
def test_paid_external_generation_without_cache_does_not_wait_for_model_edit(
    use_cache: bool, node_cache_size: int, runtime_disabled: bool
) -> None:
    model_config = _build_model()
    context = _build_context(model_config, Image.new("RGB", (16, 16)))
    provider = context._services.external_generation
    cache = MemoryInvocationCache(max_cache_size=5)
    if runtime_disabled:
        cache.disable()
        assert not cache.get_status().enabled
    services = SimpleNamespace(
        configuration=SimpleNamespace(node_cache_size=node_cache_size, multiuser=False),
        invocation_cache=cache,
        intermediates=MagicMock(),
        logger=MagicMock(),
        external_generation=provider,
    )
    context._services = services
    invocation = OpenAIImageGenerationInvocation(
        id="external_node",
        model=ModelIdentifierField.from_config(model_config),
        mode="txt2img",
        prompt="p",
        use_cache=use_cache,
    )
    provider_entered = threading.Event()

    def generate(_request):
        provider_entered.set()
        return provider.generate.return_value

    provider.generate.side_effect = generate
    results: list[BaseException | None] = []

    def run() -> None:
        try:
            invocation.invoke_internal_with_effects(context, services)
            results.append(None)
        except BaseException as error:
            results.append(error)

    cache.begin_update()
    node = threading.Thread(target=run)
    try:
        node.start()
        reached_provider_before_edit_finished = provider_entered.wait(timeout=1)
    finally:
        cache.end_update(changed=False)
        node.join(timeout=2)

    assert not node.is_alive()
    assert reached_provider_before_edit_finished
    assert results == [None]
    assert provider.generate.call_count == 1

    if runtime_disabled:
        cache.enable()
        assert cache.get_status().enabled
        invocation.invoke_internal_with_effects(context, services)
        assert provider.generate.call_count == 2
        invocation.invoke_internal_with_effects(context, services)
        assert provider.generate.call_count == 2


def test_paid_external_generation_cancels_before_the_model_edit_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_config = _build_model()
    context = _build_context(model_config, Image.new("RGB", (16, 16)))
    provider = context._services.external_generation
    cache = MemoryInvocationCache(max_cache_size=5)
    services = SimpleNamespace(
        configuration=SimpleNamespace(node_cache_size=5, multiuser=False),
        invocation_cache=cache,
        intermediates=MagicMock(),
        logger=MagicMock(),
        external_generation=provider,
    )
    context._services = services
    invocation = OpenAIImageGenerationInvocation(
        id="external_node",
        model=ModelIdentifierField.from_config(model_config),
        mode="txt2img",
        prompt="p",
    )
    node_waiting = threading.Event()
    original_sleep = baseinvocation.sleep

    def observe_wait(seconds: float) -> None:
        node_waiting.set()
        original_sleep(seconds)

    monkeypatch.setattr(baseinvocation, "sleep", observe_wait)
    results: list[BaseException | None] = []

    def run() -> None:
        try:
            invocation.invoke_internal_with_effects(context, services)
            results.append(None)
        except BaseException as error:
            results.append(error)

    cache.begin_update()
    node = threading.Thread(target=run, name="paid-node")
    try:
        node.start()
        assert node_waiting.wait(timeout=2), "paid node did not wait for its pending cache revision"
        context.util.is_canceled.return_value = True
        node.join(timeout=1)
        assert not node.is_alive(), "canceling a paid node should release the worker during a model edit"
    finally:
        cache.end_update(changed=False)
        node.join(timeout=2)

    assert not node.is_alive()
    assert len(results) == 1 and isinstance(results[0], CanceledException)
    provider.generate.assert_not_called()


@pytest.mark.parametrize("edit_starts_before_provider", [True, False], ids=["lookup", "save"])
def test_paid_external_generation_wait_times_out_while_the_model_edit_is_open(
    monkeypatch: pytest.MonkeyPatch, edit_starts_before_provider: bool
) -> None:
    monkeypatch.setattr(baseinvocation, "_PAID_CACHE_REVISION_TIMEOUT", 0)
    model_config = _build_model()
    context = _build_context(model_config, Image.new("RGB", (16, 16)))
    provider = context._services.external_generation
    cache = MemoryInvocationCache(max_cache_size=5)
    services = SimpleNamespace(
        configuration=SimpleNamespace(node_cache_size=5, multiuser=False),
        invocation_cache=cache,
        intermediates=MagicMock(),
        logger=MagicMock(),
        external_generation=provider,
    )
    context._services = services
    invocation = OpenAIImageGenerationInvocation(
        id="external_node",
        model=ModelIdentifierField.from_config(model_config),
        mode="txt2img",
        prompt="p",
    )
    writer_ready = threading.Event()

    def begin_edit() -> None:
        cache.begin_update()
        writer_ready.set()

    editor = threading.Thread(target=begin_edit)

    def generate(_request) -> ExternalGenerationResult:
        editor.start()
        assert writer_ready.wait(timeout=2), "the cache read guard survived provider dispatch"
        return provider.generate.return_value

    if edit_starts_before_provider:
        begin_edit()
    else:
        provider.generate.side_effect = generate

    results: list[BaseException | baseinvocation.BaseInvocationOutput] = []

    def run() -> None:
        try:
            results.append(invocation.invoke_internal_with_effects(context, services).output)
        except BaseException as error:
            results.append(error)

    node = threading.Thread(target=run)
    try:
        node.start()
        assert writer_ready.wait(timeout=2)
        node.join(timeout=1)
        assert not node.is_alive(), "the cache revision wait exceeded its deadline"
    finally:
        if editor.ident is not None:
            editor.join(timeout=3)
        if writer_ready.is_set():
            cache.end_update(changed=True)
        node.join(timeout=2)

    assert len(results) == 1
    if edit_starts_before_provider:
        assert isinstance(results[0], TimeoutError)
        provider.generate.assert_not_called()
    else:
        assert isinstance(results[0], ImageCollectionOutput)
        assert results[0].collection == [ImageField(image_name="result.png")]
        provider.generate.assert_called_once()
