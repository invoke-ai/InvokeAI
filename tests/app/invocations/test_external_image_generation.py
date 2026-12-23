import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

from invokeai.app.invocations.baseinvocation import Classification
from invokeai.app.invocations.external_image_generation import (
    AlibabaCloudImageGenerationInvocation,
    AtlasCloudImageGenerationInvocation,
    ExternalImageGenerationInvocation,
    GeminiImageGenerationInvocation,
    OpenAIImageGenerationInvocation,
    SeedreamImageGenerationInvocation,
)
from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.services.external_generation.errors import ExternalProviderCapabilityError
from invokeai.app.services.external_generation.external_generation_base import ExternalProvider
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGeneratedImage,
    ExternalGenerationRequest,
    ExternalGenerationResult,
)
from invokeai.app.services.external_generation.external_generation_default import ExternalGenerationService
from invokeai.app.services.shared.graph import Graph, GraphExecutionState
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities
from tests.fixtures.external_catalog import CATALOG, catalog_starter


def _build_model() -> ExternalApiModelConfig:
    return ExternalApiModelConfig(
        key="external_test",
        name="External Test",
        provider_id="openai",
        provider_model_id="gpt-image-2",
        capabilities=ExternalModelCapabilities(
            modes=["txt2img"],
            supports_reference_images=True,
            supports_seed=True,
        ),
    )


def _build_context(model_config: ExternalApiModelConfig, generated_image: Image.Image) -> MagicMock:
    context = MagicMock()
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
        "gpt-image-2",
        provider_options={"quality": "high"},
    )

    assert provider.requests[0].provider_options == {"quality": "high", "background": "auto"}
    assert metadata["external_options"] == {"quality": "high", "background": "auto"}
    assert metadata["external_provider"] == "openai"
    assert metadata["external_model_id"] == "gpt-image-2"
    assert "openai_quality" not in metadata


def test_generic_node_leaves_unset_nullable_options_out_of_the_metadata() -> None:
    _, metadata = _run_through_service(
        ExternalImageGenerationInvocation, "gemini", "gemini-2.5-flash-image", provider_options={"temperature": 0.5}
    )

    assert metadata["external_options"] == {"temperature": 0.5}


def test_generic_node_records_no_options_for_a_model_that_declares_none() -> None:
    _, metadata = _run_through_service(ExternalImageGenerationInvocation, "alibabacloud", "qwen-image-2.0")

    assert "external_options" not in metadata


def test_generic_node_rejects_an_option_the_model_does_not_declare() -> None:
    with pytest.raises(ExternalProviderCapabilityError, match="Unknown option 'quality' for qwen-image-2.0"):
        _run_through_service(
            ExternalImageGenerationInvocation, "alibabacloud", "qwen-image-2.0", provider_options={"quality": "high"}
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
        "gpt-image-2",
        quality="low",
        background="opaque",
        input_fidelity="high",
        reference_images=[ImageField(image_name="ref.png")],
    )

    # `gpt-image-2` declares no input fidelity, so the node's value is ignored on the wire but still recorded.
    assert provider.requests[0].provider_options == {"quality": "low", "background": "opaque"}
    assert (metadata["openai_quality"], metadata["openai_background"], metadata["openai_input_fidelity"]) == (
        "low",
        "opaque",
        "high",
    )
    assert "external_options" not in metadata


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
        _run_through_service(OpenAIImageGenerationInvocation, "openai", "gpt-image-2", input_fidelity="high")

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["openai_image_generation: ignoring options that gpt-image-2 does not declare: input_fidelity"]
    assert "high" not in warnings[0]


def test_a_provider_node_does_not_warn_when_the_model_declares_its_options(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="test"):
        _run_through_service(OpenAIImageGenerationInvocation, "openai", "gpt-image-2")

    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


def test_the_generic_node_passes_the_sampling_fields_through_the_service() -> None:
    provider, _ = _run_through_service(
        ExternalImageGenerationInvocation,
        "atlascloud",
        "black-forest-labs/flux-dev",
        negative_prompt="blurry",
        steps=30,
        guidance=4.0,
    )

    request = provider.requests[0]
    # Flux dev takes steps and guidance but no negative prompt, which the service drops.
    assert (request.negative_prompt, request.steps, request.guidance, request.strength) == (None, 30, 4.0, None)


def test_the_provider_nodes_have_no_sampling_fields() -> None:
    for node in (OpenAIImageGenerationInvocation, AtlasCloudImageGenerationInvocation):
        assert not {"negative_prompt", "steps", "guidance", "strength"} & set(node.model_fields)


def test_the_seedream_node_with_an_init_image_reaches_the_protocol_as_img2img() -> None:
    provider, _ = _run_through_service(
        SeedreamImageGenerationInvocation,
        "seedream",
        "seedream-5-0-260128",
        init_image=ImageField(image_name="init.png"),
    )

    request = provider.requests[0]
    assert request.mode == "img2img"
    assert request.init_image is not None


def test_the_generic_node_with_an_init_image_on_an_edit_only_model_passes_its_minimum() -> None:
    provider, _ = _run_through_service(
        ExternalImageGenerationInvocation,
        "atlascloud",
        "black-forest-labs/flux-2-pro/edit",
        init_image=ImageField(image_name="init.png"),
    )

    assert provider.requests[0].mode == "img2img"
