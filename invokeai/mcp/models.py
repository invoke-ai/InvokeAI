"""Read-only discovery of installed models for MCP clients."""

from heapq import nsmallest
from math import ceil
from typing import Annotated, Any

from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field, ValidationError
from starlette.requests import Request

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.model_records import ModelRecordOrderBy, UnknownModelException
from invokeai.app.services.model_records.missing_models import is_model_missing
from invokeai.app.services.shared.database.queries.models import MAX_KEY_LENGTH
from invokeai.app.services.shared.workflow_graph_builder import InvalidWorkflowInputError
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.roles import role_variant, serves_as
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.mcp.auth import require_mcp_user
from invokeai.mcp.catalog import (
    _MAX_PAGE,
    _MAX_PER_PAGE,
    WorkflowRevision,
    _bounded_page,
    _model_inputs,
    _workflow_parameters,
    require_workflow_revision,
)
from invokeai.mcp.model_compatibility import is_local_model, is_main_model, model_compatibility
from invokeai.mcp.model_inputs import match_model_field, model_field_compatibility

_DEFAULT_FIELDS = {
    "width",
    "height",
    "steps",
    "scheduler",
    "cfg_scale",
    "cfg_rescale_multiplier",
    "guidance",
    "vae_precision",
    "weight",
    "weight_min",
    "weight_max",
}
_SUBTYPE_FIELDS = (
    "branch",
    "expert",
    "has_dual_expert",
    "components_only",
    "control_architecture",
    "cond_in_channels",
    "latent_channels",
)


def _summary(model: AnyModelConfig) -> dict[str, Any]:
    settings = getattr(model, "default_settings", None)
    phrases = getattr(model, "trigger_phrases", None) or ()
    return {
        "key": model.key,
        "name": model.name,
        "type": model.type,
        "base": model.base,
        "format": model.format,
        "roles": [role.model_dump(mode="json", include={"type", "format", "variant"}) for role in model.roles],
        "variant": getattr(model, "variant", None),
        **{field: value for field in _SUBTYPE_FIELDS if (value := getattr(model, field, None)) is not None},
        "description": model.description[:512] if model.description else None,
        "trigger_phrases": nsmallest(16, (phrase for phrase in phrases if len(phrase) <= 128)),
        "default_settings": settings.model_dump(mode="json", include=_DEFAULT_FIELDS, exclude_none=True)
        if settings
        else {},
    }


def _workflow_model_field(
    workflow_id: str | None, revision: str | None, field_name: str | None
) -> tuple[dict[str, Any] | None, bool]:
    if workflow_id is None and revision is None and field_name is None:
        return None, False
    if workflow_id is None or revision is None or field_name is None:
        raise ToolError("Provide workflow_id, revision and field_name together")
    workflow = require_workflow_revision(workflow_id, revision)
    try:
        models = _model_inputs(workflow)
        for parameter in _workflow_parameters(workflow, models):
            if parameter["name"] == field_name and "model_filters" in parameter:
                return parameter, models.has_selection(parameter["node_id"], "vae_model")
    except InvalidWorkflowInputError as error:
        raise ToolError("Workflow graph is invalid or cannot be described") from error
    raise ToolError("field_name must be the exact name of an exposed model parameter from describe_workflow")


def list_models(
    ctx: Context[Any, Request],
    model_type: ModelType | None = None,
    base: BaseModelType | None = None,
    variant: Annotated[str, Field(min_length=1, max_length=128)] | None = None,
    query: Annotated[str, Field(min_length=1, max_length=255)] | None = None,
    compatible_with: Annotated[str, Field(min_length=1, max_length=MAX_KEY_LENGTH)] | None = None,
    workflow_id: Annotated[str, Field(min_length=1)] | None = None,
    revision: WorkflowRevision | None = None,
    field_name: Annotated[str, Field(min_length=1)] | None = None,
    page: Annotated[int, Field(strict=True, ge=0, le=_MAX_PAGE)] = 0,
    per_page: Annotated[int, Field(strict=True, ge=1, le=_MAX_PER_PAGE)] = 20,
) -> dict[str, Any]:
    """List installed local models by name and key, starting at page zero.

    Search names and keys by case-insensitive substring. model_type includes secondary roles and selects
    the variant to match. Pass a main model key as compatible_with to omit known mismatches. Results marked
    unknown lack enough information to confirm compatibility. Matches do not guarantee successful generation.
    To filter by an exposed model input, supply workflow_id, revision and field_name together. Use
    the exact parameter name (node_id::field) returned by describe_workflow as field_name.
    """
    require_mcp_user(ctx)
    page, per_page = _bounded_page(page, per_page)
    parameter, vae_override = _workflow_model_field(workflow_id, revision, field_name)
    services = ApiDependencies.invoker.services
    store = services.model_manager.store
    models_path = services.configuration.models_path
    main = None
    if compatible_with is not None:
        try:
            main = store.get_model(compatible_with)
        except (UnknownModelException, ValidationError):
            raise ToolError("compatible_with must identify an installed main model") from None
        if not is_main_model(main) or is_model_missing(main, models_path):
            raise ToolError("compatible_with must identify an installed main model")

    needle = query.casefold() if query else ""
    start = page * per_page
    items = []
    total = 0
    # The store orders by folded name then key, but its type filter only sees the primary type.
    for model in store.search_by_attr(base_model=base, order_by=ModelRecordOrderBy.Name):
        if needle and needle not in model.name.casefold() and needle not in model.key.casefold():
            continue
        if parameter is not None:
            view = match_model_field(model, parameter)
            if view is None or (model_type is not None and model_type != view.type):
                continue
            if variant is not None and getattr(view, "variant", None) != variant:
                continue
            match = (
                model_field_compatibility(view, main, parameter["field_name"], vae_override=vae_override)
                if main is not None
                else None
            )
        else:
            if not is_local_model(model) or (model_type is not None and not serves_as(model, model_type)):
                continue
            if variant is not None and role_variant(model, model_type or model.type) != variant:
                continue
            match = model_compatibility(model, main, model_type) if main is not None else None
        if (match and match[0] == "incompatible") or is_model_missing(model, models_path):
            continue
        if start <= total < start + per_page:
            item = _summary(model)
            if match:
                item.update(compatibility=match[0], match_reason=match[1])
            items.append(item)
        total += 1

    return {"page": page, "per_page": per_page, "pages": ceil(total / per_page), "total": total, "items": items}
