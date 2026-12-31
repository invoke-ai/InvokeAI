from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from invokeai.app.services.invocation_services import InvocationServices
from invokeai.mcp.catalog import describe_workflow
from invokeai.mcp.models import list_models
from tests.app.api import test_mcp_submission as submission

mock_sqlite_database = submission.mock_sqlite_database
services = submission.services
install_model = submission.install_model


def _describe_loader(services: InvocationServices, family: str, fields: list[str], **saved: str) -> dict[str, Any]:
    inputs = {name: {"value": {"key": value}} for name, value in saved.items()}
    workflow = submission._submission_workflow(
        nodes=[submission._workflow_node("loader", f"{family}_model_loader", inputs)],
        exposed_fields=[{"nodeId": "loader", "fieldName": field} for field in fields],
    )
    record = submission._save_workflow(services, workflow)
    return describe_workflow(submission._ctx("submission-owner"), record.workflow_id)


def _install_flux(install_model: Any) -> None:
    install_model("plain", "flux", format="checkpoint", variant="dev")
    install_model("t5", "any", "t5_encoder", "checkpoint")
    install_model("clip", "any", "clip_embed", "checkpoint", variant="large")
    install_model("vae", "flux", "vae", "checkpoint")


def test_flux_components_depend_on_the_selected_main(services: InvocationServices, install_model: Any) -> None:
    _install_flux(install_model)
    components = {"t5_encoder_model": "t5", "clip_embed_model": "clip", "vae_model": "vae"}
    description = _describe_loader(services, "flux", ["model", *components])
    assert description["missing_parameters"] == ["loader::model"]
    hint = description["parameters"][0]["input_schema"]["description"]
    assert all(part in hint for part in ("T5", "CLIP", "VAE", "SDNQ"))
    selected = {"loader::model": {"key": "plain"}}
    with pytest.raises(ToolError) as exc:
        submission._call_submit(parameters=selected)
    assert all(f"loader::{name}" in str(exc.value) for name in components)
    submission._assert_no_submission(services)
    selected.update({f"loader::{name}": {"key": key} for name, key in components.items()})
    submission._call_submit(parameters=selected)
    loader = submission._queued_graph(services).nodes["loader"]
    assert (loader.t5_encoder_model.key, loader.clip_embed_model.key, loader.vae_model.key) == ("t5", "clip", "vae")


def test_flux_saved_main_distinguishes_partial_and_complete_sdnq(
    services: InvocationServices, install_model: Any
) -> None:
    parts = {
        name: {"path_or_prefix": name, "model_type": "main"}
        for name in ("transformer", "vae", "text_encoder", "tokenizer", "text_encoder_2", "tokenizer_2")
    }
    install_model("complete", "flux", format="sdnq_quantized", variant="dev", submodels=parts)
    del parts["tokenizer_2"]
    install_model("partial", "flux", format="sdnq_quantized", variant="dev", submodels=parts)
    fields = ["model", "t5_encoder_model", "clip_embed_model", "vae_model"]
    description = _describe_loader(services, "flux", fields, model="partial")
    assert description["missing_parameters"] == [f"loader::{field}" for field in fields[1:]]
    submission._call_submit(parameters={"loader::model": {"key": "complete"}})
    assert submission._queued_graph(services).nodes["loader"].model.key == "complete"


def test_connected_flux_main_and_encoder_respect_hidden_and_exposed_fields(
    services: InvocationServices, install_model: Any
) -> None:
    _install_flux(install_model)
    workflow = submission._submission_workflow(
        nodes=[
            submission._workflow_node("loader", "flux_model_loader", {"clip_embed_model": {"value": {"key": "clip"}}}),
            submission._workflow_node("primary", "model_identifier", {"model": {"value": {"key": "plain"}}}),
            submission._workflow_node("encoder", "model_identifier", {"model": {"value": {"key": "t5"}}}),
        ],
        edges=[
            {"source": node, "sourceHandle": "model", "target": "loader", "targetHandle": field, "type": "default"}
            for node, field in (("primary", "model"), ("encoder", "t5_encoder_model"))
        ],
        exposed_fields=[{"nodeId": "loader", "fieldName": "vae_model"}],
    )
    record = submission._save_workflow(services, workflow)
    description = describe_workflow(submission._ctx("submission-owner"), record.workflow_id)
    assert not description["unsupported"]
    assert description["missing_parameters"] == ["loader::vae_model"]
    submission._call_submit(parameters={"loader::vae_model": {"key": "vae"}})
    assert submission._queued_graph(services).nodes["loader"].vae_model.key == "vae"


@pytest.mark.parametrize("vae_override", [False, True])
def test_wan_source_must_supply_a_matching_vae_only_when_used(
    services: InvocationServices, install_model: Any, vae_override: bool
) -> None:
    install_model("transformer", "wan", format="checkpoint", variant="t2v_a14b")
    install_model("i2v", "wan", variant="i2v_a14b")
    install_model("ti2v", "wan", variant="ti2v_5b")
    install_model("vae", "wan", "vae", "checkpoint", latent_channels=16)
    saved = {"vae_model": "vae"} if vae_override else {}
    description = _describe_loader(
        services, "wan", ["component_source", "vae_model"], model="transformer", component_source="ti2v", **saved
    )
    source = "loader::component_source"
    assert description["missing_parameters"] == ([] if vae_override else [source])
    assert not description["unsupported"]
    result = list_models(
        submission._ctx("submission-owner"),
        workflow_id=description["workflow_id"],
        revision=description["revision"],
        field_name=source,
        compatible_with="transformer",
    )
    expected = {"i2v", "ti2v"} if vae_override else {"i2v"}
    assert {item["key"]: item["compatibility"] for item in result["items"]} == dict.fromkeys(expected, "compatible")
    if not vae_override:
        with pytest.raises(ToolError, match=source):
            submission._call_submit()
        submission._assert_no_submission(services)
    submission._call_submit(parameters={} if vae_override else {"loader::vae_model": {"key": "vae"}})
    loader = submission._queued_graph(services).nodes["loader"]
    assert (loader.component_source.key, loader.vae_model.key) == ("ti2v", "vae")


def test_wan_sources_follow_their_own_transformer_when_encoders_meet(
    services: InvocationServices, install_model: Any
) -> None:
    nodes = [submission._workflow_node("switch", "if", {})]
    for key, variant in [("large", "t2v_a14b"), ("small", "ti2v_5b")]:
        install_model(key, "wan", format="checkpoint", variant=variant)
        install_model(f"{key}-folder", "wan", variant=variant)
        inputs = {"model": {"value": {"key": key}}, "component_source": {"value": {"key": f"{key}-folder"}}}
        nodes.append(submission._workflow_node(key, "wan_model_loader", inputs))
    workflow = submission._submission_workflow(
        nodes=nodes,
        edges=submission._model_edges(
            [
                ("large", "wan_t5_encoder", "switch", "true_input"),
                ("small", "wan_t5_encoder", "switch", "false_input"),
            ]
        ),
        exposed_fields=[{"nodeId": node, "fieldName": "component_source"} for node in ("large", "small")],
    )
    record = submission._save_workflow(services, workflow)
    description = describe_workflow(submission._ctx("submission-owner"), record.workflow_id)
    assert not description["missing_parameters"] and not description["unsupported"]
    with pytest.raises(ToolError, match="large::component_source"):
        submission._call_submit(parameters={"large::component_source": {"key": "small-folder"}})
    submission._assert_no_submission(services)
    submission._call_submit()
    graph = submission._queued_graph(services)
    assert graph.nodes["large"].component_source.key == "large-folder"
    assert graph.nodes["small"].component_source.key == "small-folder"


def test_wan_missing_source_can_be_replaced_by_standalone_components(
    services: InvocationServices, install_model: Any
) -> None:
    install_model("single", "wan", format="gguf_quantized", variant="ti2v_5b")
    install_model("vae", "wan", "vae", "checkpoint", latent_channels=48)
    install_model("t5", "any", "wan_t5_encoder", "wan_t5_encoder")
    fields = ["component_source", "vae_model", "wan_t5_encoder_model"]
    description = _describe_loader(services, "wan", fields, model="single")
    assert description["missing_parameters"] == ["loader::component_source"]
    choices = description["parameters"][0]["selection_error"]
    assert "loader::vae_model" in choices and "loader::wan_t5_encoder_model" in choices
    with pytest.raises(ToolError, match="wan_t5_encoder_model"):
        submission._call_submit(parameters={"loader::vae_model": {"key": "vae"}})
    submission._assert_no_submission(services)
    submission._call_submit(
        parameters={"loader::vae_model": {"key": "vae"}, "loader::wan_t5_encoder_model": {"key": "t5"}}
    )
    loader = submission._queued_graph(services).nodes["loader"]
    assert loader.component_source is None and loader.wan_t5_encoder_model.key == "t5"


def test_hidden_missing_wan_components_are_reported_without_exposing_saved_keys(
    services: InvocationServices, install_model: Any
) -> None:
    install_model("private-transformer", "wan", format="checkpoint", variant="ti2v_5b")
    install_model("folder", "wan", variant="ti2v_5b")
    description = _describe_loader(services, "wan", ["model", "vae_model"], model="private-transformer")
    assert description["unsupported"]
    assert description["missing_parameters"] == ["loader::vae_model"]
    with pytest.raises(ToolError, match="hidden model") as exc:
        submission._call_submit()
    assert "private-transformer" not in str(exc.value)
    submission._assert_no_submission(services)
    submission._call_submit(parameters={"loader::model": {"key": "folder"}})
    assert submission._queued_graph(services).nodes["loader"].model.key == "folder"


@pytest.mark.parametrize("loader", ["flux2_klein_lora_loader", "flux2_klein_regional_lora_loader"])
def test_klein_lora_loaders_offer_klein_variants_only(services: InvocationServices, loader: str) -> None:
    workflow = submission._submission_workflow(
        nodes=[submission._workflow_node("loader", loader, {})],
        exposed_fields=[{"nodeId": "loader", "fieldName": "lora"}],
    )
    record = submission._save_workflow(services, workflow)

    description = describe_workflow(submission._ctx("submission-owner"), record.workflow_id)

    variants = description["parameters"][0]["model_filters"]["variant"]
    assert "klein_4b" in variants and "dev" not in variants
