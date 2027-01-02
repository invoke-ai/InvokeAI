import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

from invokeai.app.invocations import baseinvocation
from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    Classification,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.external_image_generation import (
    AlibabaCloudImageGenerationInvocation,
    AtlasCloudImageGenerationInvocation,
    ExternalImageGenerationInvocation,
    GeminiImageGenerationInvocation,
    OpenAIImageGenerationInvocation,
    SeedreamImageGenerationInvocation,
)
from invokeai.app.invocations.fields import ImageField, InputField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.primitives import ImageCollectionOutput
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.external_generation.errors import (
    ExternalProviderCapabilityError,
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_generation_base import ExternalProvider
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGeneratedImage,
    ExternalGenerationRequest,
    ExternalGenerationResult,
)
from invokeai.app.services.external_generation.external_generation_default import ExternalGenerationService
from invokeai.app.services.external_generation.image_utils import encode_image_base64
from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache
from invokeai.app.services.model_load.model_load_default import ModelLoadService
from invokeai.app.services.model_records import ModelRecordChanges, ModelRecordServiceSQL, UnknownModelException
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.graph import Graph, GraphExecutionState
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities
from invokeai.backend.model_manager.configs.siglip import SigLIP_Diffusers_Config
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, ModelCache
from invokeai.backend.util.logging import InvokeAILogger
from tests.fixtures.external_catalog import CATALOG, build_provider, catalog_starter
from tests.fixtures.sqlite_database import create_mock_sqlite_database
from tests.test_nodes import AnyTypeTestInvocation


@invocation_output("greedy_dynamic_input_test_output")
class GreedyDynamicInputTestOutput(BaseInvocationOutput):
    pass


@invocation("greedy_dynamic_input_test", version="1.0.0")
class GreedyDynamicInputTestInvocation(BaseInvocation):
    """A node whose dynamic input hook also claims its real field."""

    number: int = InputField(default=0)

    @classmethod
    def accepts_dynamic_input(cls, field_name: str) -> bool:
        return True

    def invoke(self, context: InvocationContext) -> GreedyDynamicInputTestOutput:
        return GreedyDynamicInputTestOutput()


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


@pytest.fixture
def paid_model_records(tmp_path: Path):
    configuration = InvokeAIAppConfig(use_memory_db=True, models_dir=tmp_path, node_cache_size=5)
    logger = InvokeAILogger.get_logger()
    store = ModelRecordServiceSQL(create_mock_sqlite_database(configuration, logger), logger)
    model = _build_model()
    store.add_model(model)
    store.add_model(
        SigLIP_Diffusers_Config(
            key="local", path="siglip", name="siglip", hash="abc", file_size=1, source="test", source_type="path"
        )
    )
    loader = ModelLoadService(
        app_config=configuration,
        ram_cache=ModelCache(
            execution_device_working_mem_gb=1.0,
            enable_partial_loading=False,
            keep_ram_copy_of_weights=True,
            max_ram_cache_size_gb=1.0,
            max_vram_cache_size_gb=0.0,
            execution_device="cpu",
            shared_cpu_weights=None,
            logger=logger,
        ),
    )
    context = _build_context(model, Image.new("RGB", (16, 16)))
    context.models.get_config.side_effect = lambda identifier: store.get_model(identifier.key)
    services = SimpleNamespace(
        configuration=configuration,
        invocation_cache=MemoryInvocationCache(max_cache_size=configuration.node_cache_size),
        intermediates=MagicMock(),
        logger=logger,
        model_manager=SimpleNamespace(store=store),
        external_generation=context._services.external_generation,
    )
    loader.start(SimpleNamespace(services=services))
    context._services = services
    invocation = OpenAIImageGenerationInvocation(model=ModelIdentifierField.from_config(model), prompt="p")
    return loader, store, model, invocation, context, services


def test_paid_cache_ignores_local_record_changes_but_invalidates_its_own_record(paid_model_records) -> None:
    loader, store, model, invocation, context, services = paid_model_records
    generate = services.external_generation.generate

    def run():
        return invocation.invoke_internal_with_effects(context, services).output

    run()
    loader.apply_record_change("local", lambda: store.update_model("local", ModelRecordChanges(name="renamed")))
    run()
    assert generate.call_count == 1
    loader.apply_record_change("local", lambda: store.update_model("local", ModelRecordChanges(cpu_only=True)))
    run()
    assert generate.call_count == 1
    loader.apply_record_deletion("local", lambda: store.del_model("local"))
    run()
    assert generate.call_count == 1

    other_model = ExternalApiModelConfig(
        key="other-external",
        name="Other external model",
        provider_id=model.provider_id,
        provider_model_id="other-model",
        capabilities=model.capabilities,
    )
    store.add_model(other_model)
    loader.apply_record_change(
        other_model.key,
        lambda: store.update_model(other_model.key, ModelRecordChanges(provider_model_id="another-model")),
    )
    run()
    assert generate.call_count == 1

    loader.apply_record_change(model.key, lambda: store.update_model(model.key, ModelRecordChanges(name="renamed")))
    run()
    assert generate.call_count == 1
    loader.apply_record_change(
        model.key, lambda: store.update_model(model.key, ModelRecordChanges(provider_model_id="gpt-image-1-mini"))
    )
    run()
    run()
    assert generate.call_count == 2
    assert generate.call_args.args[0].model.provider_model_id == "gpt-image-1-mini"

    loader.apply_record_deletion(model.key, lambda: store.del_model(model.key))
    with pytest.raises(UnknownModelException):
        run()
    assert generate.call_count == 2
    store.add_model(model)
    run()
    assert generate.call_count == 3


@pytest.mark.parametrize("change", ["provider-model-id", "capabilities", "delete"])
def test_paid_cache_observes_own_record_change_while_model_load_lock_is_held(
    monkeypatch: pytest.MonkeyPatch, paid_model_records, change: str
) -> None:
    loader, store, model, invocation, context, services = paid_model_records
    generate = services.external_generation.generate

    def run():
        return invocation.invoke_internal_with_effects(context, services).output

    def edit():
        if change == "delete":
            loader.apply_record_deletion(model.key, lambda: store.del_model(model.key))
        else:
            changes = (
                ModelRecordChanges(provider_model_id="gpt-image-1-mini")
                if change == "provider-model-id"
                else ModelRecordChanges(capabilities=ExternalModelCapabilities(supports_seed=False))
            )
            loader.apply_record_change(model.key, lambda: store.update_model(model.key, changes))

    run()
    lock_attempted = threading.Event()
    edit_or_lock_attempt_finished = threading.Event()
    write_lock = MODEL_LOAD_LOCK.write_lock

    @contextmanager
    def signal_lock_attempt():
        lock_attempted.set()
        edit_or_lock_attempt_finished.set()
        with write_lock():
            yield

    monkeypatch.setattr(MODEL_LOAD_LOCK, "write_lock", signal_lock_attempt)
    monkeypatch.setattr(baseinvocation, "_PAID_CACHE_REVISION_TIMEOUT", 0)
    with ThreadPoolExecutor(max_workers=1) as executor, write_lock():
        edit_result = executor.submit(edit)
        edit_result.add_done_callback(lambda _: edit_or_lock_attempt_finished.set())
        assert edit_or_lock_attempt_finished.wait(timeout=5)
        assert not lock_attempted.is_set(), "an external record edit waited for a local model load"
        edit_result.result(timeout=5)

        if change == "delete":
            with pytest.raises(UnknownModelException):
                run()
            assert generate.call_count == 1
            store.add_model(model)

        assert run().collection == [ImageField(image_name="result.png")]
        run()
        assert generate.call_count == 2
        used_model = generate.call_args.args[0].model
        if change == "provider-model-id":
            assert used_model.provider_model_id == "gpt-image-1-mini"
        elif change == "capabilities":
            assert not used_model.capabilities.supports_seed


@pytest.mark.parametrize("warm_cache", [False, True], ids=["miss-and-save", "hit"])
def test_paid_cache_finishes_while_unrelated_deletion_waits_for_model_load_lock(
    monkeypatch: pytest.MonkeyPatch, paid_model_records, warm_cache: bool
) -> None:
    loader, store, _, invocation, context, services = paid_model_records
    generate = services.external_generation.generate

    def run():
        return invocation.invoke_internal_with_effects(context, services).output

    if warm_cache:
        run()

    deletion_at_lock = threading.Event()
    write_lock = MODEL_LOAD_LOCK.write_lock

    @contextmanager
    def signal_lock_attempt():
        deletion_at_lock.set()
        with write_lock():
            yield

    monkeypatch.setattr(MODEL_LOAD_LOCK, "write_lock", signal_lock_attempt)
    monkeypatch.setattr(baseinvocation, "_PAID_CACHE_REVISION_TIMEOUT", 0)
    with ThreadPoolExecutor() as executor:
        with write_lock():
            deletion = executor.submit(loader.apply_record_deletion, "local", lambda: store.del_model("local"))
            assert deletion_at_lock.wait(timeout=5)
            assert not deletion.done()
            assert run().collection == [ImageField(image_name="result.png")]
            assert generate.call_count == 1
            assert not deletion.done()
        deletion.result(timeout=5)

    run()
    assert generate.call_count == 1


def test_paid_cache_rejects_in_flight_result_after_its_model_is_deleted_and_readded(paid_model_records) -> None:
    loader, store, model, invocation, context, services = paid_model_records
    generate = services.external_generation.generate
    provider_entered = threading.Event()
    provider_release = threading.Event()

    def run():
        return invocation.invoke_internal_with_effects(context, services).output

    def complete_request(_request):
        provider_entered.set()
        assert provider_release.wait(timeout=5)
        return generate.return_value

    generate.side_effect = complete_request
    with ThreadPoolExecutor() as executor:
        in_flight = executor.submit(run)
        try:
            assert provider_entered.wait(timeout=5)
            deletion = executor.submit(loader.apply_record_deletion, model.key, lambda: store.del_model(model.key))
            deletion.result(timeout=5)
            store.add_model(model)
        finally:
            provider_release.set()
        assert in_flight.result(timeout=5).collection == [ImageField(image_name="result.png")]

    run()
    run()
    assert generate.call_count == 2


def test_paid_provider_failure_is_propagated_and_retry_can_cache(paid_model_records) -> None:
    _, _, _, invocation, context, services = paid_model_records
    generate = services.external_generation.generate
    failure = ExternalProviderRequestError("provider failed")
    generate.side_effect = [failure, generate.return_value]

    with pytest.raises(ExternalProviderRequestError) as exc:
        invocation.invoke_internal_with_effects(context, services)
    assert exc.value is failure

    invocation.invoke_internal_with_effects(context, services)
    invocation.invoke_internal_with_effects(context, services)
    assert generate.call_count == 2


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


def test_generic_node_refuses_too_many_inputs_before_loading_any_image() -> None:
    model_config = ExternalApiModelConfig(
        key="minimax_test",
        name="MiniMax H3-Image",
        provider_id="minimax",
        provider_model_id="MiniMax-H3-Image",
        capabilities=ExternalModelCapabilities(modes=["txt2img", "img2img"], supports_reference_images=True),
    )
    context = _build_context(model_config, Image.new("RGB", (16, 16)))
    context._services.external_generation = ExternalGenerationService({}, logging.getLogger("test"), catalog=CATALOG)
    context.images.get_pil.side_effect = AssertionError("An oversized request must not load images")

    invocation = ExternalImageGenerationInvocation(
        id="external_node",
        model=ModelIdentifierField.from_config(model_config),
        mode="img2img",
        prompt="A prompt",
        init_image=ImageField(image_name="init.png"),
        reference_images=[ImageField(image_name=f"ref-{index}.png") for index in range(16)],
    )

    with pytest.raises(ExternalProviderCapabilityError, match="at most 16 inputs"):
        invocation.invoke(context)

    context.images.get_pil.assert_not_called()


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


class _RecordingProvider(ExternalProvider):
    """Stands in for a provider's HTTP client behind the real service, so option handling runs for real."""

    def __init__(self, provider_id: str) -> None:
        from invokeai.app.services.config.config_default import InvokeAIAppConfig

        super().__init__(InvokeAIAppConfig(), logging.getLogger("test"))
        self.provider_id = provider_id
        self.requests: list[ExternalGenerationRequest] = []

    def is_configured(self) -> bool:
        return True

    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        self.requests.append(request)
        return ExternalGenerationResult(
            images=[ExternalGeneratedImage(image=Image.new("RGB", (16, 16)), seed=7)], provider_request_id="req-1"
        )


def _catalog_model(provider_id: str, provider_model_id: str) -> ExternalApiModelConfig:
    return ExternalApiModelConfig(
        key=f"{provider_id}_model",
        name=provider_model_id,
        provider_id=provider_id,
        provider_model_id=provider_model_id,
        capabilities=catalog_starter(f"external://{provider_id}/{provider_model_id}").capabilities,
    )


def _run_through_service(
    invocation_type: type, provider_id: str, provider_model_id: str, **fields: Any
) -> tuple[_RecordingProvider, dict[str, Any]]:
    """Runs a node against the real service and the bundled catalog; returns the provider and the saved metadata."""
    model_config = _catalog_model(provider_id, provider_model_id)
    provider = _RecordingProvider(provider_id)
    context = _build_context(model_config, Image.new("RGB", (16, 16)))
    context._services.external_generation = ExternalGenerationService(
        {provider_id: provider}, logging.getLogger("test"), catalog=CATALOG
    )
    context.logger = logging.getLogger("test")
    invocation_type(
        id="node", model=ModelIdentifierField.from_config(model_config), prompt="a prompt", **fields
    ).invoke(context)
    return provider, context.images.save.call_args.kwargs["metadata"].root


def test_generic_node_validates_defaults_and_records_the_effective_options() -> None:
    provider, metadata = _run_through_service(
        ExternalImageGenerationInvocation,
        "openai",
        "gpt-image-1",
        provider_options={"quality": "high"},
    )

    assert provider.requests[0].provider_options == {"quality": "high", "background": "auto"}
    assert metadata["external_options"] == {"quality": "high", "background": "auto"}
    assert metadata["external_provider"] == "openai"
    assert metadata["external_model_id"] == "gpt-image-1"
    assert "openai_quality" not in metadata


def test_generic_node_leaves_unset_nullable_options_out_of_the_metadata() -> None:
    _, metadata = _run_through_service(
        ExternalImageGenerationInvocation, "gemini", "gemini-2.5-flash-image", provider_options={"temperature": 0.5}
    )

    assert metadata["external_options"] == {"temperature": 0.5}


def test_generic_node_records_no_options_for_a_model_that_declares_none() -> None:
    _, metadata = _run_through_service(ExternalImageGenerationInvocation, "openai", "dall-e-3")

    assert "external_options" not in metadata


def test_generic_node_rejects_an_option_the_model_does_not_declare() -> None:
    with pytest.raises(ExternalProviderCapabilityError, match="Unknown option 'quality' for dall-e-3"):
        _run_through_service(
            ExternalImageGenerationInvocation, "openai", "dall-e-3", provider_options={"quality": "high"}
        )


def _run_connected_option_graph(
    provider_model_id: str, option_edges: dict[str, Any], direct_options: dict[str, Any] | None = None
) -> tuple[_RecordingProvider, dict[str, Any]]:
    """Runs the generic node in a real graph whose option inputs are fed by primitive nodes through edges."""
    from invokeai.app.invocations.primitives import FloatInvocation, StringInvocation
    from invokeai.app.services.shared.graph import Edge, EdgeConnection

    provider_id = "openai" if provider_model_id.startswith(("gpt", "dall")) else "gemini"
    model_config = _catalog_model(provider_id, provider_model_id)
    provider = _RecordingProvider(provider_id)
    context = _build_context(model_config, Image.new("RGB", (16, 16)))
    context._services.external_generation = ExternalGenerationService(
        {provider_id: provider}, logging.getLogger("test"), catalog=CATALOG
    )
    context.logger = logging.getLogger("test")

    graph = Graph()
    graph.add_node(
        ExternalImageGenerationInvocation(
            id="node",
            model=ModelIdentifierField.from_config(model_config),
            prompt="a prompt",
            provider_options=direct_options or {},
        )
    )
    for option, value in option_edges.items():
        source = (
            FloatInvocation(id=f"src_{option}", value=value)
            if isinstance(value, float)
            else StringInvocation(id=f"src_{option}", value=value)
        )
        graph.add_node(source)
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id=source.id, field="value"),
                destination=EdgeConnection(node_id="node", field=f"external_option::{option}"),
            )
        )

    session = GraphExecutionState(graph=graph)
    while (node := session.next()) is not None:
        session.complete(node.id, node.invoke(context))
    return provider, context.images.save.call_args.kwargs["metadata"].root


def test_a_connected_option_reaches_the_request_and_the_metadata() -> None:
    provider, metadata = _run_connected_option_graph("gpt-image-1", {"quality": "high"})

    assert provider.requests[0].provider_options == {"quality": "high", "background": "auto"}
    assert metadata["external_options"] == {"quality": "high", "background": "auto"}


def test_a_connected_option_overrides_a_direct_value_for_the_same_key() -> None:
    provider, metadata = _run_connected_option_graph(
        "gemini-2.5-flash-image", {"temperature": 1.5}, direct_options={"temperature": 0.5}
    )

    assert provider.requests[0].provider_options == {"temperature": 1.5, "thinking_level": None}
    assert metadata["external_options"] == {"temperature": 1.5}


def test_a_connected_option_the_model_does_not_declare_fails_with_the_unknown_option_error() -> None:
    with pytest.raises(ExternalProviderCapabilityError, match="Unknown option 'quality' for dall-e-3"):
        _run_connected_option_graph("dall-e-3", {"quality": "high"})


def test_an_iterated_option_runs_once_per_value_with_its_own_options() -> None:
    from invokeai.app.invocations.primitives import StringCollectionInvocation
    from invokeai.app.services.shared.graph import CollectInvocation, Edge, EdgeConnection, IterateInvocation

    model_config = _catalog_model("openai", "gpt-image-1")
    provider = _RecordingProvider("openai")
    context = _build_context(model_config, Image.new("RGB", (16, 16)))
    context._services.external_generation = ExternalGenerationService(
        {"openai": provider}, logging.getLogger("test"), catalog=CATALOG
    )
    context.logger = logging.getLogger("test")

    graph = Graph()
    graph.add_node(StringCollectionInvocation(id="values", collection=["low", "high"]))
    graph.add_node(IterateInvocation(id="iterate"))
    graph.add_node(
        ExternalImageGenerationInvocation(
            id="node", model=ModelIdentifierField.from_config(model_config), prompt="a prompt"
        )
    )
    graph.add_node(CollectInvocation(id="collect"))
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="values", field="collection"),
            destination=EdgeConnection(node_id="iterate", field="collection"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="iterate", field="item"),
            destination=EdgeConnection(node_id="node", field="external_option::quality"),
        )
    )
    graph.add_edge(
        Edge(
            source=EdgeConnection(node_id="node", field="collection"),
            destination=EdgeConnection(node_id="collect", field="item"),
        )
    )
    graph.validate_self()

    saved_options: list[dict[str, Any]] = []
    context.images.save.side_effect = lambda **kwargs: (
        saved_options.append(kwargs["metadata"].root["external_options"]) or SimpleNamespace(image_name="r.png")
    )
    session = GraphExecutionState(graph=graph)
    while (node := session.next()) is not None:
        session.complete(node.id, node.invoke(context))

    assert [r.provider_options["quality"] for r in provider.requests] == ["low", "high"]
    assert [o["quality"] for o in saved_options] == ["low", "high"]


def test_a_connected_option_value_is_part_of_the_invocation_cache_key() -> None:
    from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache

    model = ModelIdentifierField.from_config(_catalog_model("openai", "gpt-image-1"))
    low = ExternalImageGenerationInvocation(id="a", model=model, prompt="p")
    high = ExternalImageGenerationInvocation(id="b", model=model, prompt="p")
    low.set_dynamic_input("external_option::quality", "low")
    high.set_dynamic_input("external_option::quality", "high")

    assert MemoryInvocationCache.create_key(low) != MemoryInvocationCache.create_key(high)


def test_only_the_generic_node_accepts_option_inputs() -> None:
    assert ExternalImageGenerationInvocation.accepts_dynamic_input("external_option::quality")
    assert not ExternalImageGenerationInvocation.accepts_dynamic_input("external_option::")
    assert not ExternalImageGenerationInvocation.accepts_dynamic_input("quality")
    assert not OpenAIImageGenerationInvocation.accepts_dynamic_input("external_option::quality")


def test_a_dynamic_edge_to_a_node_that_does_not_accept_it_is_rejected() -> None:
    from invokeai.app.invocations.primitives import StringInvocation
    from invokeai.app.services.shared.graph import Edge, EdgeConnection
    from invokeai.app.services.shared.graph_validation import InvalidEdgeError

    graph = Graph()
    graph.add_node(StringInvocation(id="src", value="high"))
    graph.add_node(
        OpenAIImageGenerationInvocation(id="node", model=ModelIdentifierField.from_config(_build_model()), prompt="p")
    )
    with pytest.raises(InvalidEdgeError):
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id="src", field="value"),
                destination=EdgeConnection(node_id="node", field="external_option::quality"),
            )
        )


@pytest.mark.parametrize(
    "node",
    [
        OpenAIImageGenerationInvocation,
        GeminiImageGenerationInvocation,
        SeedreamImageGenerationInvocation,
        AlibabaCloudImageGenerationInvocation,
        AtlasCloudImageGenerationInvocation,
    ],
)
def test_the_provider_nodes_are_deprecated_but_keep_their_type_and_version(node: type) -> None:
    assert node.UIConfig.classification == Classification.Deprecated
    assert node.UIConfig.version == ("1.1.0" if node is SeedreamImageGenerationInvocation else "1.0.0")
    assert "provider_options" not in node.model_fields


def test_the_openai_node_sends_its_fields_as_options_and_keeps_its_metadata() -> None:
    provider, metadata = _run_through_service(
        OpenAIImageGenerationInvocation,
        "openai",
        "gpt-image-1",
        quality="low",
        background="transparent",
        input_fidelity="high",
        reference_images=[ImageField(image_name="ref.png")],
    )

    assert provider.requests[0].provider_options == {
        "quality": "low",
        "background": "transparent",
        "input_fidelity": "high",
    }
    assert (metadata["openai_quality"], metadata["openai_background"], metadata["openai_input_fidelity"]) == (
        "low",
        "transparent",
        "high",
    )
    assert "external_options" not in metadata


def test_the_openai_node_records_no_option_it_did_not_send() -> None:
    provider, metadata = _run_through_service(OpenAIImageGenerationInvocation, "openai", "dall-e-3", quality="high")

    assert provider.requests[0].provider_options == {}
    assert not [key for key in metadata if key.startswith("openai_")]

    # Input fidelity only applies to requests with an image.
    _, metadata = _run_through_service(OpenAIImageGenerationInvocation, "openai", "gpt-image-1", input_fidelity="high")

    assert "openai_input_fidelity" not in metadata
    assert metadata["openai_quality"] == "auto"


def test_the_gemini_node_sends_only_the_options_it_was_given() -> None:
    provider, metadata = _run_through_service(
        GeminiImageGenerationInvocation, "gemini", "gemini-2.5-flash-image", temperature=0.4, thinking_level="minimal"
    )

    assert provider.requests[0].provider_options == {"temperature": 0.4, "thinking_level": "minimal"}
    assert (metadata["gemini_temperature"], metadata["gemini_thinking_level"]) == (0.4, "minimal")

    provider, metadata = _run_through_service(GeminiImageGenerationInvocation, "gemini", "gemini-2.5-flash-image")

    assert provider.requests[0].provider_options == {"temperature": None, "thinking_level": None}
    assert not [key for key in metadata if key.startswith("gemini_")]


def test_the_seedream_node_sends_both_flags_and_records_them() -> None:
    provider, metadata = _run_through_service(
        SeedreamImageGenerationInvocation, "seedream", "seedream-5-0-260128", watermark=True
    )

    assert provider.requests[0].provider_options == {"watermark": True, "optimize_prompt": False}
    assert (metadata["seedream_watermark"], metadata["seedream_optimize_prompt"]) == (True, False)


def test_the_provider_nodes_without_options_send_none() -> None:
    provider, metadata = _run_through_service(AlibabaCloudImageGenerationInvocation, "alibabacloud", "qwen-image-2.0")

    assert provider.requests[0].provider_options == {}
    assert not [key for key in metadata if key.startswith(("openai_", "gemini_", "seedream_", "external_options"))]


def test_a_provider_node_warns_once_about_options_the_model_does_not_declare(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="test"):
        _run_through_service(OpenAIImageGenerationInvocation, "openai", "dall-e-3", quality="high")

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["openai_image_generation: ignoring options that dall-e-3 does not declare: quality, background"]
    assert "high" not in warnings[0]


def test_a_provider_node_does_not_warn_when_the_model_declares_its_options(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="test"):
        _run_through_service(OpenAIImageGenerationInvocation, "openai", "gpt-image-1")

    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


@pytest.mark.parametrize("option_edge_first", [True, False])
def test_a_connected_option_wins_over_connected_provider_options_in_either_edge_order(option_edge_first: bool) -> None:
    from invokeai.app.invocations.primitives import FloatInvocation
    from invokeai.app.services.shared.graph import Edge, EdgeConnection

    model_config = _catalog_model("gemini", "gemini-2.5-flash-image")
    provider = _RecordingProvider("gemini")
    context = _build_context(model_config, Image.new("RGB", (16, 16)))
    context._services.external_generation = ExternalGenerationService(
        {"gemini": provider}, logging.getLogger("test"), catalog=CATALOG
    )
    context.logger = logging.getLogger("test")

    graph = Graph()
    graph.add_node(AnyTypeTestInvocation(id="options", value={"temperature": 0.5}))
    graph.add_node(FloatInvocation(id="temperature", value=1.5))
    graph.add_node(
        ExternalImageGenerationInvocation(
            id="node", model=ModelIdentifierField.from_config(model_config), prompt="a prompt"
        )
    )
    edges = [
        Edge(
            source=EdgeConnection(node_id="temperature", field="value"),
            destination=EdgeConnection(node_id="node", field="external_option::temperature"),
        ),
        Edge(
            source=EdgeConnection(node_id="options", field="value"),
            destination=EdgeConnection(node_id="node", field="provider_options"),
        ),
    ]
    for edge in edges if option_edge_first else reversed(edges):
        graph.add_edge(edge)

    session = GraphExecutionState(graph=graph)
    while (node := session.next()) is not None:
        session.complete(node.id, node.invoke(context))

    assert provider.requests[0].provider_options["temperature"] == 1.5


def test_the_dynamic_input_hook_does_not_skip_the_checks_of_a_real_field() -> None:
    from invokeai.app.invocations.primitives import StringInvocation
    from invokeai.app.services.shared.graph import Edge, EdgeConnection
    from invokeai.app.services.shared.graph_validation import InvalidEdgeError

    graph = Graph()
    graph.add_node(StringInvocation(id="src", value="not a number"))
    graph.add_node(GreedyDynamicInputTestInvocation(id="node"))

    with pytest.raises(InvalidEdgeError):
        graph.add_edge(
            Edge(
                source=EdgeConnection(node_id="src", field="value"),
                destination=EdgeConnection(node_id="node", field="number"),
            )
        )


class _Accepted:
    ok = True
    status_code = 200
    text = ""
    headers: dict[str, str] = {}

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


def _run_over_http(
    monkeypatch: pytest.MonkeyPatch,
    invocation_type: type,
    provider_id: str,
    model: ExternalApiModelConfig,
    **fields: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs a node against the real service and protocol; returns the HTTP requests and the saved metadata."""
    encoded = encode_image_base64(Image.new("RGB", (8, 8)))
    responses = {
        "openai": {"data": [{"b64_json": encoded}]},
        "seedream": {"data": [{"b64_json": encoded}]},
        "gemini": {"candidates": [{"content": {"parts": [{"inlineData": {"data": encoded}}]}}]},
    }
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> _Accepted:
        calls.append({"url": url, **kwargs})
        return _Accepted(responses[provider_id])

    monkeypatch.setattr("requests.post", fake_post)
    config = InvokeAIAppConfig(**{f"external_{provider_id}_api_key": "key"})
    context = _build_context(model, Image.new("RGB", (16, 16)))
    context._services.external_generation = ExternalGenerationService(
        {provider_id: build_provider(provider_id, config, logging.getLogger("test"))},
        logging.getLogger("test"),
        catalog=CATALOG,
    )
    context.logger = logging.getLogger("test")
    invocation_type(id="node", model=ModelIdentifierField.from_config(model), prompt="a prompt", **fields).invoke(
        context
    )
    metadata = context.images.save.call_args.kwargs["metadata"].root if context.images.save.called else {}
    return calls, metadata


def _uncatalogued_model(provider_id: str) -> ExternalApiModelConfig:
    return ExternalApiModelConfig(
        key="custom",
        name="Custom",
        provider_id=provider_id,
        provider_model_id="custom-model",
        capabilities=ExternalModelCapabilities(modes=["txt2img"]),
    )


def test_a_custom_gemini_model_still_gets_the_options_of_the_provider_node(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, metadata = _run_over_http(
        monkeypatch,
        GeminiImageGenerationInvocation,
        "gemini",
        _uncatalogued_model("gemini"),
        temperature=0.4,
        thinking_level="high",
    )

    generation_config = calls[0]["json"]["generationConfig"]
    assert generation_config["temperature"] == 0.4
    assert generation_config["thinkingConfig"] == {"thinkingLevel": "HIGH"}
    assert (metadata["gemini_temperature"], metadata["gemini_thinking_level"]) == (0.4, "high")


def test_a_custom_seedream_model_still_gets_the_options_of_the_provider_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, metadata = _run_over_http(
        monkeypatch,
        SeedreamImageGenerationInvocation,
        "seedream",
        _uncatalogued_model("seedream"),
        watermark=True,
        optimize_prompt=True,
    )

    assert calls[0]["json"]["watermark"] is True
    assert calls[0]["json"]["optimize_prompt_options"] == {"optimize_prompt": True}
    assert (metadata["seedream_watermark"], metadata["seedream_optimize_prompt"]) == (True, True)


def test_a_custom_openai_model_records_none_of_the_options_it_is_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, metadata = _run_over_http(
        monkeypatch, OpenAIImageGenerationInvocation, "openai", _uncatalogued_model("openai"), quality="high"
    )

    assert "quality" not in calls[0]["json"]
    assert not [key for key in metadata if key.startswith("openai_")]


@pytest.mark.parametrize("node", [ExternalImageGenerationInvocation, OpenAIImageGenerationInvocation])
def test_an_init_image_in_the_default_mode_is_edited(monkeypatch: pytest.MonkeyPatch, node: type) -> None:
    fields: dict[str, Any] = (
        {"input_fidelity": "high"}
        if node is OpenAIImageGenerationInvocation
        else {"provider_options": {"input_fidelity": "high"}}
    )

    calls, _ = _run_over_http(
        monkeypatch,
        node,
        "openai",
        _catalog_model("openai", "gpt-image-1"),
        init_image=ImageField(image_name="init.png"),
        **fields,
    )

    assert calls[0]["url"].endswith("/v1/images/edits")
    assert [name for name, _ in calls[0]["files"]] == ["image"]
    assert calls[0]["data"]["input_fidelity"] == "high"


@pytest.mark.parametrize(
    ("provider_id", "model_id", "remedy"),
    [
        ("openai", "dall-e-3", "Remove the init_image"),
        ("gemini", "gemini-2.5-flash-image", "Pass the image in reference_images instead"),
    ],
)
def test_the_generic_node_refuses_an_init_image_for_a_model_without_img2img(
    monkeypatch: pytest.MonkeyPatch, provider_id: str, model_id: str, remedy: str
) -> None:
    with pytest.raises(ExternalProviderCapabilityError, match=f"does not take an init image .* {remedy}"):
        _run_over_http(
            monkeypatch,
            ExternalImageGenerationInvocation,
            provider_id,
            _catalog_model(provider_id, model_id),
            init_image=ImageField(image_name="init.png"),
        )


def test_an_explicit_img2img_keeps_the_plain_mode_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ExternalProviderCapabilityError, match="Mode 'img2img' is not supported by dall-e-3"):
        _run_over_http(
            monkeypatch,
            ExternalImageGenerationInvocation,
            "openai",
            _catalog_model("openai", "dall-e-3"),
            mode="img2img",
            init_image=ImageField(image_name="init.png"),
        )


@pytest.mark.parametrize(
    ("provider_id", "values", "sent"),
    [
        ("gemini", {"temperature": 0.4, "thinking_level": None}, ("generationConfig", "temperature", 0.4)),
        ("seedream", {"watermark": True, "optimize_prompt": False}, (None, "watermark", True)),
    ],
)
def test_the_generic_node_sends_the_options_the_api_serves_for_a_custom_model(
    monkeypatch: pytest.MonkeyPatch, provider_id: str, values: dict[str, Any], sent: tuple[str | None, str, Any]
) -> None:
    # The editors build `provider_options` from the options of the API record, which is the overlaid config.
    served = CATALOG.apply_to_config(_uncatalogued_model(provider_id)).options
    assert served is not None
    assert [option.key for option in served] == list(values)

    calls, _ = _run_over_http(
        monkeypatch,
        ExternalImageGenerationInvocation,
        provider_id,
        _uncatalogued_model(provider_id),
        provider_options={option.key: values[option.key] for option in served},
    )

    parent, key, value = sent
    body = calls[0]["json"] if parent is None else calls[0]["json"][parent]
    assert body[key] == value


def test_external_invocation_cache_uses_current_model_revision() -> None:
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

    cache.begin_update(model_key=model_config.key)
    cache.end_update(changed=True, model_key=model_config.key)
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
        cache.begin_update(model_key=model_config.key)
        writer_ready.set()
        try:
            with MODEL_LOAD_LOCK.write_lock():
                pass
        finally:
            cache.end_update(changed=edit_changed, model_key=model_config.key)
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

    cache.begin_update(model_key=model_config.key)
    node = threading.Thread(target=run)
    try:
        node.start()
        reached_provider_before_edit_finished = provider_entered.wait(timeout=1)
    finally:
        cache.end_update(changed=False, model_key=model_config.key)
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

    cache.begin_update(model_key=model_config.key)
    node = threading.Thread(target=run, name="paid-node")
    try:
        node.start()
        assert node_waiting.wait(timeout=2), "paid node did not wait for its pending cache revision"
        context.util.is_canceled.return_value = True
        node.join(timeout=1)
        assert not node.is_alive(), "canceling a paid node should release the worker during a model edit"
    finally:
        cache.end_update(changed=False, model_key=model_config.key)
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
        cache.begin_update(model_key=model_config.key)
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
            cache.end_update(changed=True, model_key=model_config.key)
        node.join(timeout=2)

    assert len(results) == 1
    if edit_starts_before_provider:
        assert isinstance(results[0], TimeoutError)
        provider.generate.assert_not_called()
    else:
        assert isinstance(results[0], ImageCollectionOutput)
        assert results[0].collection == [ImageField(image_name="result.png")]
        provider.generate.assert_called_once()
