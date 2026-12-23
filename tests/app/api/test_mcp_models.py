import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.model_records import ModelRecordServiceSQL
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowWithoutID
from invokeai.app.services.workflow_records.workflow_records_default import WorkflowRecordsStorage
from invokeai.backend.model_manager.configs.controlnet import ControlNet_Checkpoint_Anima_Config
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.lora import (
    LoRA_LyCORIS_SD1_Config,
    LoRA_LyCORIS_SD3_Config,
    LoRA_LyCORIS_SDXL_Config,
)
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_Flux2_Config,
    Main_Checkpoint_Ideogram4_Config,
    Main_Diffusers_SD1_Config,
    Main_Diffusers_SD3_Config,
)
from invokeai.mcp.auth import MCP_USER_SCOPE_KEY
from invokeai.mcp.server import create_mcp_server
from tests.fixtures.database import capture_statements
from tests.fixtures.model_roles import text_llm_qwen3_folder


@pytest.fixture
def inventory(database: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModelRecordServiceSQL:
    store = ModelRecordServiceSQL(database, logging.getLogger(__name__))
    services = SimpleNamespace(
        model_manager=SimpleNamespace(store=store),
        configuration=SimpleNamespace(models_path=tmp_path),
        workflow_records=WorkflowRecordsStorage(database),
        logger=logging.getLogger(__name__),
    )
    monkeypatch.setattr(ApiDependencies, "invoker", SimpleNamespace(services=services), raising=False)
    return store


def _record(key: str, name: str) -> dict[str, Any]:
    return {
        "key": key,
        "name": name,
        "path": f"{key}.safetensors",
        "file_size": 1,
        "hash": f"hash-{key}",
        "source": "https://private.test/file?secret",
        "source_type": "url",
        "source_api_response": "private payload",
    }


def _call(name: str, **filters: Any) -> dict[str, Any]:
    token = TokenData(user_id="reader", email="reader@mcp.test", is_admin=False)
    ctx = SimpleNamespace(
        request_context=SimpleNamespace(request=SimpleNamespace(scope={"state": {MCP_USER_SCOPE_KEY: token}}))
    )
    result = asyncio.run(create_mcp_server().call_tool(name, filters, context=ctx))
    return result.structured_content


def _list(**filters: Any) -> dict[str, Any]:
    return _call("list_models", **filters)


def test_pages_contain_only_installed_local_models_in_name_then_key_order(
    inventory: ModelRecordServiceSQL, tmp_path: Path
) -> None:
    for key, name in [("b", "Same"), ("z", "alpha"), ("a", "Same"), ("gone", "AAA")]:
        model = inventory.add_model(LoRA_LyCORIS_SD1_Config(**_record(key, name)))
        if key != "gone":
            (tmp_path / model.path).touch()
    inventory.add_model(
        ExternalApiModelConfig(
            name="AAA", provider_id="paid", provider_model_id="remote", capabilities=ExternalModelCapabilities()
        )
    )

    first = _list(per_page=2)
    assert (first["total"], first["pages"], first["page"], first["per_page"]) == (3, 2, 0, 2)
    assert [item["key"] for item in first["items"]] == ["z", "a"]
    assert [item["key"] for item in _list(page=1, per_page=2)["items"]] == ["b"]
    assert _list(page=2, per_page=2)["items"] == []


def test_search_filters_before_paging_and_returns_only_safe_metadata(
    inventory: ModelRecordServiceSQL, tmp_path: Path
) -> None:
    for model in [
        LoRA_LyCORIS_SDXL_Config(**_record("sdxl", "Rose")),
        LoRA_LyCORIS_SD1_Config(**_record("other", "Blue")),
        LoRA_LyCORIS_SD1_Config(
            **_record("unique-key", "Rose"),
            trigger_phrases={"z", "a", "b" * 129},
            default_settings={"weight": 0.7},
            description="d" * 1000,
        ),
    ]:
        inventory.add_model(model)
        (tmp_path / model.path).touch()

    result = _list(model_type="lora", base="sd-1", query="ROs", per_page=1)
    assert result["total"] == 1
    assert result["items"] == [
        {
            "key": "unique-key",
            "name": "Rose",
            "type": "lora",
            "base": "sd-1",
            "format": "lycoris",
            "roles": [],
            "variant": None,
            "trigger_phrases": ["a", "z"],
            "default_settings": {"weight": 0.7},
            "description": "d" * 512,
        }
    ]
    assert _list(query="UNIQUE")["items"] == result["items"]
    assert _list(model_type="control_lora")["total"] == 0


def test_filter_uses_the_requested_roles_variant(inventory: ModelRecordServiceSQL, tmp_path: Path) -> None:
    for model in [text_llm_qwen3_folder("multi"), text_llm_qwen3_folder("llm", None)]:
        inventory.add_model(model)
        (tmp_path / model.path).mkdir(parents=True)

    main = inventory.add_model(Main_Checkpoint_Flux2_Config(**_record("klein", "Klein"), variant="klein_4b"))
    (tmp_path / main.path).touch()
    result = _list(model_type="qwen3_encoder", variant="qwen3_4b", compatible_with=main.key)
    assert result["total"] == 1
    item = result["items"][0]
    assert (item["key"], item["type"], item["compatibility"]) == ("multi", "text_llm", "compatible")
    assert item["roles"] == [{"type": "qwen3_encoder", "format": "qwen3_encoder", "variant": "qwen3_4b"}]
    assert _list(model_type="text_llm", variant="qwen3_4b")["items"] == []
    assert _list(model_type="qwen3_encoder", variant="qwen3_8b")["items"] == []


def test_compatibility_filters_before_pagination_without_per_candidate_queries(
    inventory: ModelRecordServiceSQL, database: Database, tmp_path: Path
) -> None:
    main = Main_Diffusers_SD3_Config(
        **_record("main", "Main"),
        variant="sd3_medium",
        default_settings={"steps": 30, "vae": "/secret/local", "components": {"clip": "private"}},
    )
    for model in [
        main,
        LoRA_LyCORIS_SD3_Config(**_record("wrong", "A"), variant="sd3_large"),
        LoRA_LyCORIS_SD3_Config(**_record("fits", "B"), variant="sd3_medium"),
        LoRA_LyCORIS_SD3_Config(**_record("unknown", "C")),
        LoRA_LyCORIS_SDXL_Config(**_record("other", "D")),
    ]:
        inventory.add_model(model)
        (tmp_path / model.path).touch()

    assert _list(model_type="main")["items"][0]["default_settings"] == {"steps": 30}
    with capture_statements(database) as statements:
        first = _list(model_type="lora", compatible_with="main", per_page=1)
    assert len(statements) <= 2
    assert first["total"] == 2
    second = _list(model_type="lora", compatible_with="main", per_page=1, page=1)
    for page, key, status in [(first, "fits", "compatible"), (second, "unknown", "unknown")]:
        item = page["items"][0]
        assert (item["key"], item["compatibility"]) == (key, status)
        assert item["match_reason"]


def test_inventory_distinguishes_ideogram_branches_and_anima_control_channels(
    inventory: ModelRecordServiceSQL, tmp_path: Path
) -> None:
    for model in [
        Main_Checkpoint_Ideogram4_Config(**_record("cond", "Ideogram"), branch="conditional"),
        Main_Checkpoint_Ideogram4_Config(**_record("uncond", "Ideogram"), branch="unconditional"),
        ControlNet_Checkpoint_Anima_Config(**_record("mask", "Anima"), cond_in_channels=4),
    ]:
        inventory.add_model(model)
        (tmp_path / model.path).touch()
    items = {item["key"]: item for item in _list()["items"]}
    assert items["cond"]["branch"] == "conditional"
    assert items["uncond"]["branch"] == "unconditional"
    assert items["mask"]["cond_in_channels"] == 4


@pytest.mark.parametrize(
    ("base", "model_format", "fields", "eligible"),
    [
        ("ideogram-4", "checkpoint", {"branch": "conditional"}, True),
        ("ideogram-4", "checkpoint", {"branch": "unconditional"}, False),
        ("flux", "checkpoint", {"variant": "dev"}, True),
        ("flux", "diffusers", {"variant": "dev"}, False),
        ("minimax-h3", "diffusers", {"variant": "ref2va", "components_only": True}, True),
        ("minimax-h3", "checkpoint", {"variant": "ref2va", "pruned": False}, False),
    ],
)
def test_compatible_with_requires_a_model_that_can_fill_the_primary_loader_input(
    inventory: ModelRecordServiceSQL,
    tmp_path: Path,
    base: str,
    model_format: str,
    fields: dict[str, Any],
    eligible: bool,
) -> None:
    main = ModelConfigFactory.from_dict(
        {**_record("main", "Model"), "type": "main", "base": base, "format": model_format, **fields}
    )
    inventory.add_model(main)
    if model_format == "diffusers":
        (tmp_path / main.path).mkdir()
    else:
        (tmp_path / main.path).touch()
    if not eligible:
        with pytest.raises(ToolError, match="installed main model"):
            _list(compatible_with=main.key)
        return

    lora = ModelConfigFactory.from_dict({**_record("lora", "Style"), "type": "lora", "base": base, "format": "lycoris"})
    inventory.add_model(lora)
    (tmp_path / lora.path).touch()
    assert [item["key"] for item in _list(compatible_with=main.key, model_type="lora")["items"]] == [lora.key]


def test_rejects_ineligible_main_keys(inventory: ModelRecordServiceSQL, tmp_path: Path) -> None:
    inventory.add_model(Main_Diffusers_SD3_Config(**_record("missing", "Missing files")))
    lora = inventory.add_model(LoRA_LyCORIS_SD1_Config(**_record("lora", "LoRA")))
    (tmp_path / lora.path).touch()
    for key in ["missing", "lora", "absent"]:
        with pytest.raises(ToolError, match="installed main model"):
            _list(compatible_with=key)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("page", True),
        ("page", 1001),
        ("per_page", 0),
        ("per_page", 101),
        ("model_type", "adapter"),
        ("base", "missing"),
        ("compatible_with", ""),
    ],
)
def test_invalid_filters_fail_before_reading_records(monkeypatch: pytest.MonkeyPatch, field: str, value: Any) -> None:
    monkeypatch.delattr(ApiDependencies, "invoker", raising=False)
    with pytest.raises(ToolError, match=field):
        _list(**{field: value})


def test_requires_authenticated_context_before_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.mcp.models import list_models

    monkeypatch.delattr(ApiDependencies, "invoker", raising=False)
    with pytest.raises(PermissionError, match="Authenticated MCP"):
        list_models(ctx=SimpleNamespace())


def test_bundled_lora_filter_intersects_field_and_selected_main(
    inventory: ModelRecordServiceSQL, tmp_path: Path
) -> None:
    ApiDependencies.invoker.services.workflow_records.start(ApiDependencies.invoker)
    description = _call("describe_workflow", workflow_id="default_e71d153c-2089-43c7-bd2c-f61f37d4c1c1")
    fields = {p["field_name"]: p["name"] for p in description["parameters"]}
    selection = {"workflow_id": description["workflow_id"], "revision": description["revision"]}
    for model in [
        Main_Diffusers_SD1_Config(**_record("main", "Main"), variant="normal", prediction_type="epsilon"),
        Main_Diffusers_SD3_Config(**_record("sd3", "Wrong family")),
        LoRA_LyCORIS_SD1_Config(**_record("fits", "Style")),
        LoRA_LyCORIS_SD3_Config(**_record("wrong", "Style")),
    ]:
        inventory.add_model(model)
        (tmp_path / model.path).touch()
    lora = {**selection, "field_name": fields["lora"]}
    assert [m["key"] for m in _list(**lora)["items"]] == ["fits"]
    assert _list(**lora, model_type="main")["total"] == 0
    assert _list(**lora, compatible_with="sd3")["total"] == 0
    assert _list(**lora, compatible_with="main")["items"][0]["compatibility"] == "compatible"
    with pytest.raises(ToolError, match="field_name"):
        _list(**selection, field_name=fields["weight"])
    with pytest.raises(ToolError, match="stale"):
        _list(**{**lora, "revision": "0" * 64})


def test_public_encoder_filter_requires_the_exact_exposed_role_and_current_visibility(
    inventory: ModelRecordServiceSQL, tmp_path: Path
) -> None:
    records = ApiDependencies.invoker.services.workflow_records
    record = records.create(
        WorkflowWithoutID(
            name="Encoder",
            author="",
            description="",
            version="1.0.0",
            contact="",
            tags="",
            notes="",
            exposedFields=[{"nodeId": "loader", "fieldName": "qwen3_encoder_model"}],
            meta={"version": "3.0.0", "category": "user"},
            nodes=[{"id": "loader", "type": "invocation", "data": {"type": "flux2_klein_model_loader", "inputs": {}}}],
            edges=[],
        ),
        is_public=True,
    )
    model = inventory.add_model(text_llm_qwen3_folder("multi"))
    (tmp_path / model.path).mkdir(parents=True)
    description = _call("describe_workflow", workflow_id=record.workflow_id)
    selection = {"workflow_id": record.workflow_id, "revision": description["revision"]}
    role = {**selection, "field_name": "loader::qwen3_encoder_model"}
    assert [m["key"] for m in _list(**role, variant="qwen3_4b")["items"]] == ["multi"]
    with pytest.raises(ToolError, match="revision"):
        _list(**{**role, "revision": record.revision})
    assert _list(**role, model_type="text_llm")["items"] == []
    for name in ["loader::model", "qwen3_encoder_model"]:
        with pytest.raises(ToolError, match="field_name"):
            _list(**selection, field_name=name)
    records.delete(record.workflow_id)
    workflow = WorkflowWithoutID.model_validate(record.workflow.model_dump(exclude={"id"}))
    records.create(workflow.model_copy(update={"notes": "replacement"}), workflow_id=record.workflow_id, is_public=True)
    with pytest.raises(ToolError, match="revision is stale"):
        _list(**role)
    records.update_is_public(record.workflow_id, False)
    for workflow_id in [record.workflow_id, "missing"]:
        with pytest.raises(ToolError, match="not found or not available"):
            _list(**{**role, "workflow_id": workflow_id})


@pytest.mark.parametrize("missing", ["revision", "workflow_id", "field_name"])
def test_workflow_filter_requires_all_three_arguments(missing: str) -> None:
    selection = {"workflow_id": "id", "revision": "0" * 64, "field_name": "node::model"}
    del selection[missing]
    with pytest.raises(ToolError, match="together"):
        _list(**selection)
