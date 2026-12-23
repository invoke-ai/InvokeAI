"""Workflow catalog tools for MCP clients."""

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, get_args, get_origin

from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field
from starlette.requests import Request

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.invocations.baseinvocation import RESERVED_NODE_ATTRIBUTE_FIELD_NAMES
from invokeai.app.invocations.fields import ImageField, UIType, VideoField, WithBoard
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import (
    BoardAccess,
    BoardAccessDeniedError,
    BoardAction,
    BoardRole,
)
from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException
from invokeai.app.services.shared.media_references import MediaKind
from invokeai.app.services.shared.pagination import SQLiteDirection
from invokeai.app.services.shared.workflow_graph_builder import InvalidWorkflowInputError, resolve_workflow_edges
from invokeai.app.services.workflow_records.workflow_records_common import (
    Workflow,
    WorkflowCategory,
    WorkflowNotFoundError,
    WorkflowRecordDTO,
    WorkflowRecordOrderBy,
)
from invokeai.mcp.auth import require_mcp_user
from invokeai.mcp.media import MediaBatch, MediaUnavailable, media_input_schema
from invokeai.mcp.model_inputs import ModelInputs

WorkflowRevision = Annotated[
    str, Field(strict=True, pattern=r"^[0-9a-f]{64}$", description="The opaque revision returned by describe_workflow.")
]

_MAX_PAGE = 1_000
_MAX_PER_PAGE = 100
_JSON_SCALAR_TYPES = frozenset({"boolean", "integer", "number", "string"})
_RESOURCE_FORMATS = frozenset({"binary", "directory-path", "file-path", "path", "uri", "uri-reference", "url"})
_SEED_MODES = frozenset({"fixed", "random", "increment", "decrement"})
_INPUT_SCHEMA_KEYS = frozenset(
    {
        "anyOf",
        "const",
        "default",
        "description",
        "enum",
        "exclusiveMaximum",
        "exclusiveMinimum",
        "format",
        "maximum",
        "maxItems",
        "maxLength",
        "minimum",
        "minItems",
        "minLength",
        "multipleOf",
        "oneOf",
        "pattern",
        "title",
        "type",
        "items",
    }
)


def _bounded_page(page: int, per_page: int) -> tuple[int, int]:
    if isinstance(page, bool) or not isinstance(page, int) or page < 0 or page > _MAX_PAGE:
        raise ValueError(f"page must be between 0 and {_MAX_PAGE}")
    if isinstance(per_page, bool) or not isinstance(per_page, int) or per_page < 1:
        raise ValueError("per_page must be a positive integer")
    return page, min(per_page, _MAX_PER_PAGE)


def _tags(value: str) -> list[str]:
    return [tag.strip() for tag in value.split(",") if tag.strip()]


def list_shared_workflows(
    ctx: Context[Any, Request],
    page: Annotated[int, Field(strict=True, ge=0, le=_MAX_PAGE)] = 0,
    per_page: Annotated[int, Field(strict=True, ge=1, le=_MAX_PER_PAGE)] = 20,
) -> dict[str, Any]:
    """List built-in and published workflows, starting at page zero."""
    require_mcp_user(ctx)
    page, per_page = _bounded_page(page, per_page)
    records = ApiDependencies.invoker.services.workflow_records.get_many(
        order_by=WorkflowRecordOrderBy.Name,
        direction=SQLiteDirection.Ascending,
        categories=None,
        page=page,
        per_page=per_page,
        query=None,
        tags=None,
        has_been_opened=None,
        shared_only=True,
    )
    return {
        "page": records.page,
        "per_page": records.per_page,
        "pages": records.pages,
        "total": records.total,
        "items": [
            {
                "workflow_id": item.workflow_id,
                "name": item.name,
                "description": item.description,
                "category": item.category.value,
                "tags": _tags(item.tags),
                "is_public": item.is_public,
                "updated_at": str(item.updated_at),
            }
            for item in records.items
        ],
    }


def _form_field_references(form: Any) -> list[tuple[str, str, Mapping[str, Any] | None]]:
    if not isinstance(form, Mapping):
        return []
    elements = form.get("elements")
    root_id = form.get("rootElementId")
    if not isinstance(elements, Mapping) or not isinstance(root_id, str):
        return []

    references: list[tuple[str, str, Mapping[str, Any] | None]] = []
    stack = [root_id]
    visited: set[str] = set()
    while stack:
        element_id = stack.pop()
        if element_id in visited:
            continue
        visited.add(element_id)
        element = elements.get(element_id)
        if not isinstance(element, Mapping):
            continue

        if element.get("type") == "node-field":
            data = element.get("data")
            identifier = data.get("fieldIdentifier") if isinstance(data, Mapping) else None
            if isinstance(identifier, Mapping):
                node_id = identifier.get("nodeId")
                field_name = identifier.get("fieldName")
                if isinstance(node_id, str) and isinstance(field_name, str):
                    settings = data.get("settings")
                    references.append((node_id, field_name, settings if isinstance(settings, Mapping) else None))

        data = element.get("data")
        children = data.get("children") if isinstance(data, Mapping) else None
        if isinstance(children, Sequence) and not isinstance(children, (str, bytes)):
            stack.extend(child_id for child_id in reversed(children) if isinstance(child_id, str))
    return references


def _legacy_field_references(exposed_fields: Any) -> list[tuple[str, str, Mapping[str, Any] | None]]:
    if not isinstance(exposed_fields, Sequence) or isinstance(exposed_fields, (str, bytes)):
        return []
    references: list[tuple[str, str, Mapping[str, Any] | None]] = []
    for exposed_field in exposed_fields:
        if isinstance(exposed_field, Mapping):
            node_id = exposed_field.get("nodeId")
            field_name = exposed_field.get("fieldName")
        else:
            node_id = getattr(exposed_field, "nodeId", None)
            field_name = getattr(exposed_field, "fieldName", None)
        if isinstance(node_id, str) and isinstance(field_name, str):
            references.append((node_id, field_name, None))
    return references


def _node_maps(nodes: Any) -> dict[str, Mapping[str, Any]]:
    if not isinstance(nodes, Sequence) or isinstance(nodes, (str, bytes)):
        return {}
    by_id: dict[str, Mapping[str, Any]] = {}
    for node in nodes:
        if not isinstance(node, Mapping) or node.get("type") != "invocation":
            continue
        node_id = node.get("id")
        data = node.get("data")
        if isinstance(node_id, str) and isinstance(data, Mapping):
            # Graph compilation copies saved inputs onto the node after setting its type and other attributes.
            inputs = data.get("inputs")
            if isinstance(inputs, Mapping) and not RESERVED_NODE_ATTRIBUTE_FIELD_NAMES.isdisjoint(inputs):
                raise InvalidWorkflowInputError("Workflow inputs cannot override node attributes")
            by_id.setdefault(node_id, data)
    return by_id


def _model_inputs(workflow: Any) -> ModelInputs:
    workflow_data = {"nodes": workflow.nodes, "edges": workflow.edges}
    return ModelInputs(_node_maps(workflow.nodes), resolve_workflow_edges(workflow_data))


def _is_resource_input(
    field_name: str,
    field_info: Any,
    schema: Mapping[str, Any],
    definitions: Mapping[str, Any],
) -> bool:
    name_parts = field_name.casefold().split("_")
    if {"directory", "path", "resource"}.intersection(name_parts):
        return True
    if _schema_contains_resource_format(schema, definitions):
        return True

    return _is_resource_annotation(field_info.annotation)


def _is_resource_annotation(annotation: Any) -> bool:
    if annotation is Path:
        return True
    if isinstance(annotation, type):
        if annotation.__name__.endswith("ResourceField"):
            return True
        try:
            if issubclass(annotation, Path):
                return True
        except TypeError:
            pass
    origin = get_origin(annotation)
    return origin is not None and any(_is_resource_annotation(arg) for arg in get_args(annotation))


def _schema_contains_resource_format(
    schema: Any,
    definitions: Mapping[str, Any],
    resolving: frozenset[str] = frozenset(),
) -> bool:
    if not isinstance(schema, Mapping):
        return False

    format_ = schema.get("format")
    if isinstance(format_, str) and format_.casefold() in _RESOURCE_FORMATS:
        return True
    if "contentEncoding" in schema:
        return True

    reference = schema.get("$ref")
    if isinstance(reference, str) and reference not in resolving:
        resolved = _resolve_ref(schema, definitions)
        if resolved is not None and _schema_contains_resource_format(resolved, definitions, resolving | {reference}):
            return True

    for value in schema.values():
        if isinstance(value, Mapping) and _schema_contains_resource_format(value, definitions, resolving):
            return True
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if any(_schema_contains_resource_format(item, definitions, resolving) for item in value):
                return True
    return False


def _resolve_ref(schema: Mapping[str, Any], definitions: Mapping[str, Any]) -> Mapping[str, Any] | None:
    reference = schema.get("$ref")
    if not isinstance(reference, str) or not reference.startswith("#/$defs/"):
        return None
    definition = definitions.get(reference.rsplit("/", 1)[-1])
    if not isinstance(definition, Mapping):
        return None
    return {**definition, **{key: value for key, value in schema.items() if key != "$ref"}}


def _is_supported_schema(
    schema: Any, definitions: Mapping[str, Any], *, allow_array: bool = True, resolving: frozenset[str] = frozenset()
) -> bool:
    if not isinstance(schema, Mapping):
        return False
    reference = schema.get("$ref")
    if isinstance(reference, str):
        if reference in resolving:
            return False
        resolved = _resolve_ref(schema, definitions)
        return resolved is not None and _is_supported_schema(
            resolved, definitions, allow_array=allow_array, resolving=resolving | {reference}
        )

    schema_type = schema.get("type")
    if isinstance(schema_type, str):
        if schema_type in _JSON_SCALAR_TYPES:
            return True
        if schema_type == "array" and allow_array:
            return _is_supported_schema(schema.get("items"), definitions, allow_array=False, resolving=resolving)
        if schema_type == "null":
            return True
        return False
    if isinstance(schema_type, list):
        return any(value != "null" for value in schema_type) and all(
            value == "null" or value in _JSON_SCALAR_TYPES for value in schema_type
        )

    choices = schema.get("anyOf") or schema.get("oneOf")
    if isinstance(choices, list):
        non_null = [choice for choice in choices if not (isinstance(choice, Mapping) and choice.get("type") == "null")]
        return bool(non_null) and all(
            _is_supported_schema(choice, definitions, allow_array=allow_array, resolving=resolving)
            for choice in non_null
        )
    return False


def _public_schema(
    schema: Mapping[str, Any], definitions: Mapping[str, Any], resolving: frozenset[str] = frozenset()
) -> dict[str, Any]:
    reference = schema.get("$ref")
    if isinstance(reference, str):
        if reference in resolving:
            return {}
        resolved = _resolve_ref(schema, definitions)
        if resolved is None:
            return {}
        return _public_schema(resolved, definitions, resolving | {reference})

    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in _INPUT_SCHEMA_KEYS:
            continue
        if key == "items" and isinstance(value, Mapping):
            result[key] = _public_schema(value, definitions, resolving)
        elif key in {"anyOf", "oneOf"} and isinstance(value, list):
            result[key] = [
                _public_schema(option, definitions, resolving) if isinstance(option, Mapping) else option
                for option in value
            ]
        else:
            result[key] = value
    return result


def _schema_value_matches(
    schema: Any,
    value: Any,
    definitions: Mapping[str, Any],
    resolving: frozenset[str] = frozenset(),
) -> bool:
    if not isinstance(schema, Mapping):
        return False

    reference = schema.get("$ref")
    if isinstance(reference, str):
        if reference in resolving:
            return False
        resolved = _resolve_ref(schema, definitions)
        return resolved is not None and _schema_value_matches(resolved, value, definitions, resolving | {reference})

    any_of = schema.get("anyOf")
    one_of = schema.get("oneOf")
    if isinstance(any_of, list) and not any(
        _schema_value_matches(choice, value, definitions, resolving) for choice in any_of
    ):
        return False
    if (
        isinstance(one_of, list)
        and sum(_schema_value_matches(choice, value, definitions, resolving) for choice in one_of) != 1
    ):
        return False
    has_choices = isinstance(any_of, list) or isinstance(one_of, list)

    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        if not any(_schema_type_matches(candidate, value) for candidate in schema_type):
            return False
    elif isinstance(schema_type, str):
        if not _schema_type_matches(schema_type, value):
            return False
    elif not has_choices:
        return False

    if "const" in schema and value != schema["const"]:
        return False
    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        return False

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return False
        if isinstance(schema.get("minimum"), (int, float)) and value < schema["minimum"]:
            return False
        if isinstance(schema.get("maximum"), (int, float)) and value > schema["maximum"]:
            return False
        if isinstance(schema.get("exclusiveMinimum"), (int, float)) and value <= schema["exclusiveMinimum"]:
            return False
        if isinstance(schema.get("exclusiveMaximum"), (int, float)) and value >= schema["exclusiveMaximum"]:
            return False
        multiple_of = schema.get("multipleOf")
        if isinstance(multiple_of, (int, float)) and multiple_of > 0:
            try:
                if Fraction(str(value)) % Fraction(str(multiple_of)) != 0:
                    return False
            except (ValueError, ZeroDivisionError):
                return False

    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            return False
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            return False
        pattern = schema.get("pattern")
        if isinstance(pattern, str):
            try:
                if re.search(pattern, value) is None:
                    return False
            except re.error:
                return False

    if isinstance(value, list):
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            return False
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            return False
        items = schema.get("items")
        if items is not None and (
            not isinstance(items, Mapping)
            or not all(_schema_value_matches(items, item, definitions, resolving) for item in value)
        ):
            return False

    return True


def _schema_type_matches(schema_type: str, value: Any) -> bool:
    if schema_type == "null":
        return value is None
    if schema_type == "boolean":
        return isinstance(value, bool)
    if schema_type == "integer":
        return not isinstance(value, bool) and (
            isinstance(value, int) or (isinstance(value, float) and math.isfinite(value) and value.is_integer())
        )
    if schema_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema_type == "string":
        return isinstance(value, str)
    if schema_type == "array":
        return isinstance(value, list)
    return False


def _numeric_schema_type(schema: Mapping[str, Any]) -> str | None:
    schema_type = schema.get("type")
    if isinstance(schema_type, str) and schema_type in {"integer", "number"}:
        return schema_type
    if isinstance(schema_type, list):
        numeric_types = [value for value in schema_type if value in ("integer", "number")]
        return numeric_types[0] if len(numeric_types) == 1 else None

    choices = schema.get("anyOf") or schema.get("oneOf")
    if isinstance(choices, list):
        numeric_types = [
            _numeric_schema_type(choice)
            for choice in choices
            if isinstance(choice, Mapping) and choice.get("type") != "null"
        ]
        if numeric_types and all(value == numeric_types[0] for value in numeric_types):
            return numeric_types[0]
    return None


def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and (
        isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))
    )


def _apply_form_number_settings(schema: dict[str, Any], settings: Any) -> None:
    if not isinstance(settings, Mapping):
        return

    schema_type = _numeric_schema_type(schema)
    if schema_type is None:
        return
    expected_settings_type = "integer-field-config" if schema_type == "integer" else "float-field-config"
    if settings.get("type") not in (None, expected_settings_type):
        return

    minimum = settings.get("min")
    maximum = settings.get("max")
    minimum = minimum if _finite_number(minimum) else None
    maximum = maximum if _finite_number(maximum) else None
    inverted_bounds = minimum is not None and maximum is not None and minimum > maximum

    if minimum is not None and not inverted_bounds:
        upper = schema.get("maximum")
        exclusive_upper = schema.get("exclusiveMaximum")
        current = schema.get("minimum")
        exclusive_current = schema.get("exclusiveMinimum")
        inside_upper = (not _finite_number(upper) or minimum <= upper) and (
            not _finite_number(exclusive_upper) or minimum < exclusive_upper
        )
        narrows_lower = (
            minimum > current
            if _finite_number(current)
            else minimum > exclusive_current
            if _finite_number(exclusive_current)
            else True
        )
        if inside_upper and narrows_lower:
            schema.pop("exclusiveMinimum", None)
            schema["minimum"] = minimum

    if maximum is not None and not inverted_bounds:
        lower = schema.get("minimum")
        exclusive_lower = schema.get("exclusiveMinimum")
        current = schema.get("maximum")
        exclusive_current = schema.get("exclusiveMaximum")
        inside_lower = (not _finite_number(lower) or maximum >= lower) and (
            not _finite_number(exclusive_lower) or maximum > exclusive_lower
        )
        narrows_upper = (
            maximum < current
            if _finite_number(current)
            else maximum < exclusive_current
            if _finite_number(exclusive_current)
            else True
        )
        if inside_lower and narrows_upper:
            schema.pop("exclusiveMaximum", None)
            schema["maximum"] = maximum

    step = settings.get("step")
    step_is_valid = _finite_number(step) and step > 0
    if schema_type == "integer":
        step_is_valid = step_is_valid and isinstance(step, int)
    if step_is_valid:
        pending_schemas = [schema]
        while pending_schemas:
            branch = pending_schemas.pop()
            current_step = branch.get("multipleOf")
            if _finite_number(current_step) and current_step > 0:
                ratio = step / current_step
                if abs(ratio - round(ratio)) >= 1e-9:
                    step_is_valid = False
                    break
            pending_schemas.extend(
                choice
                for key in ("anyOf", "oneOf")
                if isinstance(branch.get(key), list)
                for choice in branch[key]
                if isinstance(choice, Mapping)
            )
    if step_is_valid:
        schema["multipleOf"] = step


def _media_kind(annotation: Any) -> MediaKind | None:
    if annotation in (ImageField, ImageField | None):
        return "image"
    if annotation in (VideoField, VideoField | None):
        return "video"
    return None


def _media_collection_kind(annotation: Any) -> MediaKind | None:
    # Collections and single-or-list inputs are saved dependencies only. Never advertise them as parameters.
    for part in (annotation, *get_args(annotation)):
        if get_origin(part) is list and (args := get_args(part)):
            return _media_kind(args[0])
    return None


def _check_media_inputs(
    models: ModelInputs,
    exposed: list[dict[str, Any]],
    user: TokenData,
    supplied: Mapping[str, Any] | None = None,
) -> None:
    """Check saved references for description or the completed run copy before queue admission."""
    public = {(p["node_id"], p["field_name"]): p for p in exposed if "media_kind" in p}
    batch = MediaBatch(user)
    pending: list[tuple[MediaKind, dict[str, Any] | None, list[Any]]] = []
    for node_id, data in models.nodes.items():
        node_type = data.get("type")
        invocation = models.invocations.get(node_type) if isinstance(node_type, str) else None
        if invocation is None:
            continue
        for field_name, field in invocation.model_fields.items():
            key = node_id, field_name
            extra = field.json_schema_extra
            if key in models.connected or not isinstance(extra, Mapping) or extra.get("field_kind") != "input":
                continue
            kind = _media_kind(field.annotation)
            collection = kind is None
            if kind is None:
                kind = _media_collection_kind(field.annotation)
                if kind is None:
                    continue

            parameter = public.get(key)
            value = models.saved_value(node_id, field_name)
            if value is None and (supplied is None or parameter is None or parameter["name"] not in supplied):
                if not extra.get("orig_required", field.is_required()):
                    continue
                if parameter is not None:
                    if supplied is not None:
                        raise ToolError(f"Missing required workflow parameter: {parameter['name']}")
                    continue
            references = value if collection and isinstance(value, list) else [value]
            if references:
                batch.reserve(kind, len(references))
                pending.append((kind, parameter, references))

    for kind, parameter, references in pending:
        try:
            name_key = f"{kind}_name"
            for reference in references:
                if not isinstance(reference, dict) or reference.keys() != {name_key}:
                    raise MediaUnavailable
                batch.record(kind, reference[name_key])
        except MediaUnavailable:
            if parameter is None:
                message = "The workflow has an unavailable hidden media input"
                if supplied is not None:
                    raise ToolError(message) from None
                models.unsupported.append(message)
            elif supplied is None:
                parameter["required"] = True
                parameter["selection_error"] = "Saved media unavailable. Choose an accessible gallery item."
            else:
                raise ToolError(
                    f"Invalid value for workflow parameter: {parameter['name']}. Choose an accessible gallery {kind}."
                ) from None
        else:
            if supplied is None and parameter is not None:
                parameter["required"] = False
                parameter["input_schema"]["default"] = references[0]


def _field_parameter(
    node_id: str,
    field_name: str,
    node_data: Mapping[str, Any],
    models: ModelInputs,
    form_settings: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    node_type = node_data.get("type")
    if not isinstance(node_type, str) or (node_id, field_name) in models.connected:
        return None
    invocation_class = models.invocations[node_type]
    if invocation_class is None or field_name not in invocation_class.model_fields:
        return None
    if node_type not in models.schemas:
        models.schemas[node_type] = invocation_class.model_json_schema()
    schema = models.schemas[node_type]
    properties = schema.get("properties")
    definitions = schema.get("$defs", {})
    field_info = invocation_class.model_fields[field_name]
    field_schema = properties.get(field_name) if isinstance(properties, Mapping) else None
    if not isinstance(field_schema, Mapping):
        return None
    if not isinstance(definitions, Mapping):
        definitions = {}
    extra = field_info.json_schema_extra
    if not isinstance(extra, Mapping):
        return None
    if (
        extra.get("field_kind") != "input"
        or extra.get("input") not in {"direct", "any"}
        or extra.get("ui_hidden") is True
        or extra.get("ui_type") == UIType.SavedWorkflow.value
    ):
        return None

    original_required = extra.get("orig_required")

    inputs = node_data.get("inputs")
    instance = inputs.get(field_name) if isinstance(inputs, Mapping) else None
    if _is_resource_input(field_name, field_info, field_schema, definitions):
        if original_required and (not isinstance(instance, Mapping) or not instance.get("value")):
            models.unsupported.append("A required file or resource input cannot be supplied through MCP")
        return None
    selection = models.fields.get((node_id, field_name))
    if kind := _media_kind(field_info.annotation):
        selection = {
            "name": f"{node_id}::{field_name}",
            "node_id": node_id,
            "field_name": field_name,
            "required": extra.get("orig_required", field_info.is_required()),
            "media_kind": kind,
            "input_schema": media_input_schema(kind),
        }
    if selection is not None:
        label = instance.get("label") if isinstance(instance, Mapping) else None
        selection["input_schema"]["title"] = (
            label if isinstance(label, str) and label else field_schema.get("title", field_name)
        )
        return selection
    if not _is_supported_schema(field_schema, definitions):
        return None

    input_schema = _public_schema(field_schema, definitions)
    # The queue omits null fields, so reloading the graph restores the invocation default.
    if original_required is True or field_info.default is not None:
        schema_type = input_schema.get("type")
        if isinstance(schema_type, list):
            input_schema["type"] = [value for value in schema_type if value != "null"]
        for key in ("anyOf", "oneOf"):
            choices = input_schema.get(key)
            if isinstance(choices, list):
                input_schema[key] = [
                    choice for choice in choices if not isinstance(choice, Mapping) or choice.get("type") != "null"
                ]
    _apply_form_number_settings(input_schema, form_settings)
    is_seed = field_name == "seed" and input_schema.get("type") == "integer"
    seed_mode = None
    if is_seed:
        raw_seed_mode = instance.get("seedMode") if isinstance(instance, Mapping) else None
        seed_mode = raw_seed_mode if isinstance(raw_seed_mode, str) and raw_seed_mode in _SEED_MODES else "fixed"
    has_saved_value = isinstance(instance, Mapping) and "value" in instance
    saved_value_is_valid = has_saved_value and _schema_value_matches(input_schema, instance["value"], definitions)
    invalid_schema_default = "default" in input_schema and not _schema_value_matches(
        input_schema, input_schema["default"], definitions
    )
    if invalid_schema_default:
        input_schema.pop("default")
    if isinstance(instance, Mapping):
        label = instance.get("label")
        if isinstance(label, str) and label:
            input_schema["title"] = label
        description = instance.get("description")
        if instance.get("descriptionOverride") is True:
            if isinstance(description, str):
                input_schema["description"] = description
            else:
                input_schema.pop("description", None)
        elif isinstance(description, str) and description:
            input_schema["description"] = description
        if saved_value_is_valid:
            input_schema["default"] = instance["value"]

    required = original_required if isinstance(original_required, bool) else "default" not in input_schema
    if invalid_schema_default:
        required = True
    if saved_value_is_valid:
        required = False
    if seed_mode == "random":
        required = False

    parameter = {
        "name": f"{node_id}::{field_name}",
        "node_id": node_id,
        "field_name": field_name,
        "required": required,
        "input_schema": input_schema,
    }
    if is_seed:
        parameter["seed_mode"] = seed_mode
    return parameter


def _workflow_parameters(workflow: Any, models: ModelInputs | None = None) -> list[dict[str, Any]]:
    models = models or _model_inputs(workflow)
    nodes = models.nodes

    def extract(references: Sequence[tuple[str, str, Mapping[str, Any] | None]]) -> list[dict[str, Any]]:
        parameters: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for node_id, field_name, form_settings in references:
            key = (node_id, field_name)
            if key in seen:
                continue
            node_data = nodes.get(node_id)
            if node_data is None:
                continue
            parameter = _field_parameter(node_id, field_name, node_data, models, form_settings)
            if parameter is not None:
                seen.add(key)
                parameters.append(parameter)
        return parameters

    form_references = _form_field_references(workflow.form)
    if form_references:
        return extract(form_references)
    return extract(_legacy_field_references(workflow.exposedFields))


def _workflow_seed_parameters(models: ModelInputs) -> list[dict[str, Any]]:
    nodes = models.nodes
    return [
        parameter
        for node_id, node_data in nodes.items()
        if (parameter := _field_parameter(node_id, "seed", node_data, models, None)) is not None
    ]


def get_shared_workflow(workflow_id: str) -> WorkflowRecordDTO | None:
    """MCP exposes only bundled and published workflows, even to owners and administrators."""
    try:
        record = ApiDependencies.invoker.services.workflow_records.get(workflow_id)
    except WorkflowNotFoundError:
        return None
    if record.workflow.meta.category is not WorkflowCategory.Default and not record.is_public:
        return None
    return record


def workflow_revision(record: WorkflowRecordDTO) -> str:
    # A deleted workflow's ID can be reused with a fresh revision counter.
    payload = record.model_dump_json(include={"workflow", "user_id", "revision"}, warnings="error")
    return hashlib.sha256(payload.encode()).hexdigest()


def require_workflow_revision(workflow_id: str, revision: str) -> Workflow:
    record = get_shared_workflow(workflow_id)
    if record is None:
        raise ToolError("Workflow not found or not available")
    if workflow_revision(record) != revision:
        raise ToolError("Workflow revision is stale. Describe the workflow again")
    return record.workflow


def writable_board(token: TokenData, board_id: str) -> BoardAccess | None:
    try:
        return ApiDependencies.invoker.services.board_access.require(
            board_id, token.user_id, token.is_admin, BoardAction.AddMedia
        )
    except (BoardRecordNotFoundException, BoardAccessDeniedError):
        return None


def _output_destinations(models: ModelInputs, token: TokenData) -> list[dict[str, Any]]:
    board_ids: set[str] = set()
    auto = False
    for node_id, data in models.nodes.items():
        node_type = data.get("type")
        if not isinstance(node_type, str) or (node_id, "board") in models.connected:
            continue
        invocation = models.invocations[node_type]
        if invocation is None or not issubclass(invocation, WithBoard):
            continue
        value = models.saved_value(node_id, "board")
        if value in (None, "auto", "none"):
            auto = True
        elif isinstance(value, Mapping) and isinstance(value.get("board_id"), str):
            board_ids.add(value["board_id"])

    destinations: list[dict[str, Any]] = []
    for board_id in sorted(board_ids):
        access = writable_board(token, board_id)
        if access is None:
            auto = True
            continue
        destinations.append(
            {
                "type": "board",
                "board_id": board_id,
                "owned_by_other": access.role is not BoardRole.Owner,
                "warning": "Anyone with access to this board may see the output.",
            }
        )
    if auto:
        destinations.append({"type": "auto"})
    return destinations


def describe_workflow(ctx: Context[Any, Request], workflow_id: str) -> dict[str, Any]:
    """Describe a built-in or published workflow and its supported inputs.

    Review output_destinations before submitting. It lists distinct static board settings in the root workflow.
    An empty list means none were found. Dynamic destinations and nested workflows may send outputs elsewhere.
    Auto means no explicit board. Submission rechecks board access.
    """
    token = require_mcp_user(ctx)
    record = get_shared_workflow(workflow_id)
    if record is None:
        return {"status": "not_found"}

    workflow = record.workflow
    try:
        models = _model_inputs(workflow)
        parameters = _workflow_parameters(workflow, models)
        models.resolve(parameters)
        _check_media_inputs(models, parameters, token)
    except InvalidWorkflowInputError as error:
        raise ToolError("Workflow graph is invalid or cannot be described") from error

    return {
        "status": "ok",
        "workflow_id": record.workflow_id,
        "revision": workflow_revision(record),
        "name": workflow.name,
        "description": workflow.description,
        "version": workflow.version,
        "category": workflow.meta.category.value,
        "tags": _tags(workflow.tags),
        "parameters": parameters,
        "missing_parameters": [parameter["name"] for parameter in parameters if parameter["required"]],
        "unsupported": models.unsupported,
        "output_destinations": _output_destinations(models, token),
    }
