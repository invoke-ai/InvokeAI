"""Model selections in shared workflows. The caller supplies references, never invocation records."""

import math
from collections.abc import Mapping
from functools import cache
from typing import Any, Literal, get_args

import networkx as nx
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.invocations.baseinvocation import BaseInvocation, InvocationRegistry
from invokeai.app.invocations.fields import LatentsField
from invokeai.app.invocations.flux2.flux2_klein_model_loader import KLEIN_TO_QWEN3_VARIANT
from invokeai.app.invocations.model import LoRAField, ModelIdentifierField, is_self_contained_sdnq_flux1_pipeline
from invokeai.app.services.model_records import UnknownModelException
from invokeai.app.services.model_records.missing_models import is_model_missing
from invokeai.app.services.shared.database.queries.models import MAX_KEY_LENGTH
from invokeai.app.services.shared.graph import Edge, is_any
from invokeai.backend.architectures import VaeFacet, require
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.roles import ModelRoleError, serves_as, view_as
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    Flux2VariantType,
    ModelFormat,
    ModelType,
    WanVariantType,
)
from invokeai.mcp.model_compatibility import is_local_model, is_main_model, model_compatibility

_COLLECTIONS = (
    list[LoRAField],
    list[LoRAField] | None,
    LoRAField | list[LoRAField],
    LoRAField | list[LoRAField] | None,
)
_MODEL_FIELDS = (*_COLLECTIONS, ModelIdentifierField, ModelIdentifierField | None)
_MAX_LORAS = 100
_COLLECTION_BASES = {
    "flux2_dev_lora_collection_loader": BaseModelType.Flux2,
    "krea2_lora_collection_loader": BaseModelType.Krea2,
}
_LOADER_HINTS = {
    "flux_model_loader": "Select T5, CLIP-L and VAE separately unless the FLUX model is a complete SDNQ pipeline.",
    "wan_model_loader": (
        "Single-file Wan models need a VAE and UMT5 encoder. A Wan Diffusers component_source can supply either or both."
    ),
}


def _reference_schema(collection: bool) -> dict[str, Any]:
    reference = {"type": "string", "minLength": 1}
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {"key": {**reference, "maxLength": MAX_KEY_LENGTH}, "name": reference},
        "oneOf": [{"required": ["key"]}, {"required": ["name"]}],
        "additionalProperties": False,
    }
    if collection:
        schema["properties"]["weight"] = {"type": "number"}
        schema["required"] = ["weight"]
        return {"type": "array", "items": schema, "maxItems": _MAX_LORAS}
    return schema


def _filters(node_type: str, name: str, extra: Mapping[str, Any]) -> dict[str, list[str]]:
    filters = {
        key: list(extra[f"ui_model_{key}"])
        for key in ("type", "base", "variant", "format")
        if extra.get(f"ui_model_{key}")
    }
    # These loaders enforce the family at invocation time but omit their editor picker hints.
    if name == "loras" and node_type in _COLLECTION_BASES:
        filters.update(type=[ModelType.LoRA], base=[_COLLECTION_BASES[node_type]])
    # Both FLUX.2 pipelines can supply a VAE. Only the transformer and LoRA slots are variant-specific.
    if name in ("model", "lora", "loras"):
        if node_type in ("flux2_dev_model_loader", "flux2_dev_lora_loader", "flux2_dev_lora_collection_loader"):
            filters["variant"] = [Flux2VariantType.Dev]
        elif node_type in (
            "flux2_klein_model_loader",
            "flux2_klein_lora_loader",
            "flux2_klein_lora_collection_loader",
            "flux2_klein_regional_lora_loader",
        ):
            filters["variant"] = list(KLEIN_TO_QWEN3_VARIANT)
    return filters


def _consumer_filters(
    node_id: str, fields: Mapping[tuple[str, str], dict[str, list[str]]], edges: list[Edge]
) -> dict[str, list[str]]:
    filters: dict[str, list[str]] = {}
    for edge in edges:
        if edge.source.node_id != node_id or edge.source.field != "model":
            continue
        constraints = fields.get((edge.destination.node_id, edge.destination.field))
        if not constraints or "type" not in constraints:
            return {}
        for key, values in constraints.items():
            filters[key] = [v for v in filters.get(key, values) if v in values]
            if not filters[key]:
                return {}
    return filters


def match_model_field(config: AnyModelConfig, parameter: Mapping[str, Any]) -> AnyModelConfig | None:
    """Return the model in the role this workflow input requests, or None if it cannot fill the input."""
    filters = parameter["model_filters"]
    if not is_local_model(config) or ("base" in filters and config.base not in filters["base"]):
        return None
    for model_type in filters["type"]:
        role = ModelType(model_type)
        if not serves_as(config, role):
            continue
        try:
            view = view_as(config, role)
        except ModelRoleError:
            continue
        if role == ModelType.Main and parameter["field_name"] == "model" and not is_main_model(view):
            continue
        if parameter["field_name"] == "unconditional_model" and getattr(view, "branch", None) != "unconditional":
            continue
        variant = getattr(view, "variant", None)
        if "variant" in filters and variant not in filters["variant"]:
            # Both FLUX.2 LoRA loaders accept untagged adapters and reject known variant conflicts.
            if not (role == ModelType.LoRA and view.base == BaseModelType.Flux2 and variant is None):
                continue
        if "format" in filters and view.format not in filters["format"]:
            continue
        return view
    return None


def model_field_compatibility(
    config: AnyModelConfig, main: AnyModelConfig, field_name: str, *, vae_override: bool = False
) -> tuple[Literal["compatible", "unknown", "incompatible"], str]:
    """Check the candidate against its selected main, including the role of a second Wan transformer."""
    if field_name == "component_source" and main.base == BaseModelType.Wan:
        if config.base != main.base or config.format != ModelFormat.Diffusers or config.type != ModelType.Main:
            return "incompatible", "Select a Wan Diffusers folder."
        if main.format == ModelFormat.Diffusers or vae_override:
            return "compatible", "The loader takes its VAE from another input."
        vaes = require(BaseModelType.Wan, VaeFacet)
        if vaes.resolve(main.variant).isdisjoint(vaes.resolve(config.variant)):
            return "incompatible", "The Wan component source has the wrong VAE for this transformer."
        return "compatible", "The Wan component source supplies a compatible VAE and encoder."
    if field_name != "transformer_low_noise_model" or main.base != BaseModelType.Wan:
        return model_compatibility(config, main, config.type)
    expert = getattr(main, "expert", "none")
    if (
        config.base != main.base
        or config.format not in (ModelFormat.Checkpoint, ModelFormat.GGUFQuantized)
        or main.key == config.key
        or main.format == ModelFormat.Diffusers
        or main.variant == WanVariantType.TI2V_5B
        or main.variant != config.variant
        or (expert != "none" and expert == config.expert)
    ):
        return "incompatible", "Select distinct, complementary single-file experts of the same Wan A14B variant."
    if expert == "none" or config.expert == "none":
        return "unknown", "One or both Wan expert tags are missing."
    return "compatible", "The two Wan experts have complementary tags and the same variant."


def _resolve_reference(
    reference: Any,
    parameter: Mapping[str, Any],
    mains: list[AnyModelConfig],
    saved: bool,
    *,
    vae_override: bool = False,
) -> AnyModelConfig:
    if not isinstance(reference, dict):
        raise ValueError("Expected a model reference")
    if saved:
        reference = {"key": reference.get("key")}
    if reference.keys() not in ({"key"}, {"name"}):
        raise ValueError("Provide only a model key or an exact name")
    value = next(iter(reference.values()))
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError("Expected a model key or an exact name")
    services = ApiDependencies.invoker.services
    store = services.model_manager.store
    if "key" in reference:
        if len(value) > MAX_KEY_LENGTH or "/" in value or "\\" in value:
            raise ValueError("Invalid model key")
        try:
            config = store.get_model(value)
            candidates = [config] if config.key == value else []
        except (UnknownModelException, ValidationError):
            candidates = []
    else:
        candidates = [config for config in store.search_by_attr(model_name=value) if config.name == value]
    matches = [
        view
        for candidate in candidates
        if (view := match_model_field(candidate, parameter)) is not None
        and all(
            model_field_compatibility(view, main, parameter["field_name"], vae_override=vae_override)[0]
            != "incompatible"
            for main in mains
        )
        and not is_model_missing(candidate, services.configuration.models_path)
    ]
    if not matches:
        raise ValueError("No compatible installed model found. Use list_models to choose a key")
    if len(matches) > 1:
        raise ValueError("Ambiguous model name. Use a model key")
    return matches[0]


def _resolve_collection(
    value: Any, parameter: Mapping[str, Any], mains: list[AnyModelConfig], saved: bool
) -> list[LoRAField]:
    if saved and isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or len(value) > _MAX_LORAS:
        raise ValueError(f"Expected a list of at most {_MAX_LORAS} weighted LoRAs")
    result = []
    for entry in value:
        if not isinstance(entry, dict):
            raise ValueError("Expected a weighted LoRA")
        weight = entry.get("weight")
        if type(weight) not in (int, float) or not math.isfinite(weight):
            raise ValueError("Expected a finite LoRA weight")
        reference = entry.get("lora") if saved else {k: v for k, v in entry.items() if k != "weight"}
        model = _resolve_reference(reference, parameter, mains, saved)
        result.append(LoRAField(lora=ModelIdentifierField.from_config(model), weight=weight))
    return result


def _carries_model(annotation: Any, include_latents: bool) -> bool:
    if annotation is ModelIdentifierField or (include_latents and annotation is LatentsField):
        return True
    if any(field.annotation is ModelIdentifierField for field in getattr(annotation, "model_fields", {}).values()):
        return True
    return any(_carries_model(option, include_latents) for option in get_args(annotation))


class ModelInputs:
    """Index unconnected model inputs, including dependencies outside the exposed form."""

    def __init__(self, nodes: dict[str, Mapping[str, Any]], edges: list[Edge]):
        self.nodes = nodes
        self.edges = edges
        self.connected = {(edge.destination.node_id, edge.destination.field): edge.source.node_id for edge in edges}
        self.unsupported: list[str] = []
        self.invocations: dict[str, type[BaseInvocation] | None] = {}
        self._node_classes: dict[str, type[BaseInvocation]] = {}
        self.schemas: dict[str, dict[str, Any]] = {}
        self.fields: dict[tuple[str, str], dict[str, Any]] = {}
        fields = {}
        identifiers = {}
        for node_id, data in nodes.items():
            node_type = data.get("type")
            if not isinstance(node_type, str):
                self.unsupported.append("Missing invocation: unknown")
                continue
            if node_type not in self.invocations:
                self.invocations[node_type] = InvocationRegistry.get_invocation_for_type(node_type)
            invocation = self.invocations[node_type]
            if invocation is None:
                missing = node_type if len(node_type) <= 128 and node_type.isidentifier() else "unknown"
                self.unsupported.append(f"Missing invocation: {missing}")
                continue
            self._node_classes[node_id] = invocation
            for name, field in invocation.model_fields.items():
                if (
                    field.annotation in _MODEL_FIELDS
                    and isinstance(field.json_schema_extra, Mapping)
                    and field.json_schema_extra.get("field_kind") == "input"
                ):
                    filters = _filters(node_type, name, field.json_schema_extra)
                    fields[node_id, name] = field, filters
                    if field.annotation in (ModelIdentifierField, ModelIdentifierField | None):
                        identifiers[node_id, name] = filters

        for (node_id, name), (field, filters) in fields.items():
            if (node_id, name) in self.connected:
                continue
            extra = field.json_schema_extra
            if nodes[node_id].get("type") == "model_identifier":
                filters = _consumer_filters(node_id, identifiers, edges)
            if (
                "type" not in filters
                or extra.get("ui_model_provider_id")
                or filters.get("base") == [BaseModelType.External]
            ):
                if extra.get("orig_required") or self.saved_value(node_id, name) is not None:
                    self.unsupported.append("A model input has no supported local model selection")
                continue
            self.fields[node_id, name] = {
                "name": f"{node_id}::{name}",
                "node_id": node_id,
                "field_name": name,
                "required": extra.get("orig_required", field.is_required()),
                "input_schema": _reference_schema(field.annotation in _COLLECTIONS),
                "model_filters": filters,
            }
            if name == "model" and (hint := _LOADER_HINTS.get(nodes[node_id]["type"])):
                self.fields[node_id, name]["input_schema"]["description"] = hint

    def saved_value(self, node_id: str, name: str) -> Any:
        inputs = self.nodes[node_id].get("inputs")
        instance = inputs.get(name) if isinstance(inputs, Mapping) else None
        return instance.get("value") if isinstance(instance, Mapping) else None

    def has_selection(self, node_id: str, name: str, parameters: Mapping[str, Any] | None = None) -> bool:
        return (
            (node_id, name) in self.connected
            or (parameters is not None and f"{node_id}::{name}" in parameters)
            or self.saved_value(node_id, name) is not None
        )

    def _check_loader_components(
        self, mains: dict[str, AnyModelConfig], public: dict[str, dict[str, Any]], parameters: Mapping[str, Any] | None
    ) -> None:
        """Check conditional loader inputs only once the main is known, including a wired model identifier."""
        for node_id, node in self.nodes.items():
            main = mains.get(self.connected.get((node_id, "model"), node_id))
            if main is None:
                continue
            if node.get("type") == "flux_model_loader" and not is_self_contained_sdnq_flux1_pipeline(main):
                components: tuple[str, ...] = ("t5_encoder_model", "clip_embed_model", "vae_model")
            elif node.get("type") == "wan_model_loader" and main.format != ModelFormat.Diffusers:
                if self.has_selection(node_id, "component_source", parameters):
                    continue
                components = ("wan_t5_encoder_model", "vae_model")
            else:
                continue
            missing = [f"{node_id}::{name}" for name in components if not self.has_selection(node_id, name, parameters)]
            if not missing:
                continue
            choices = " and ".join(missing) if all(name in public for name in missing) else None
            source = f"{node_id}::component_source"
            if main.base == BaseModelType.Wan and source in public:
                choices = f"{source} or {choices}" if choices else source
                missing = [source]
                public[source]["selection_error"] = f"Select {choices}."
            if choices is None:
                self.unsupported.append("The workflow has an unavailable hidden model input")
            elif parameters is not None:
                raise ToolError(f"Missing required workflow parameters: {choices}")
            for name in missing:
                if name in public:
                    public[name]["required"] = True

    def _model_wire(self, edge: Edge, include_latents: bool) -> bool:
        target = self._node_classes.get(edge.destination.node_id)
        if target is None or target.UIConfig.category == "metadata":
            return False
        field = target.model_fields.get(edge.destination.field)
        if field and is_any(field.annotation):
            source = self._node_classes.get(edge.source.node_id)
            field = source.get_output_annotation().model_fields.get(edge.source.field) if source else None
            # Inside a chain of generic ports (e.g. If → Collect), the typed endpoints constrain the path.
            if field and is_any(field.annotation):
                return True
        return field is not None and _carries_model(field.annotation, include_latents)

    def resolve(self, exposed: list[dict[str, Any]], parameters: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Describe safe defaults, or reconstruct checked invocation values for one submission."""
        if parameters is not None and self.unsupported:
            raise ToolError(self.unsupported[0])
        if not self.fields:
            return {}
        public = {parameter["name"]: parameter for parameter in exposed}
        resolved: dict[str, Any] = {}
        mains: dict[str, AnyModelConfig] = {}

        @cache
        def consumer_graph(include_latents: bool) -> nx.DiGraph:
            graph = nx.DiGraph()
            graph.add_nodes_from(self.nodes)
            graph.add_edges_from(
                (edge.source.node_id, edge.destination.node_id)
                for edge in self.edges
                if self._model_wire(edge, include_latents)
            )
            return graph

        def consumers(node_id: str, include_latents: bool) -> set[str]:
            return nx.descendants(consumer_graph(include_latents), node_id) | {node_id}

        main_consumers = cache(consumers)

        def is_main(parameter: dict[str, Any]) -> bool:
            return parameter["field_name"] == "model" and parameter["model_filters"]["type"] == [ModelType.Main]

        for parameter in sorted(self.fields.values(), key=lambda p: not is_main(p)):
            node_id, field = parameter["node_id"], parameter["field_name"]
            name = parameter["name"]
            saved = parameters is None or name not in parameters
            value = self.saved_value(node_id, field) if saved else parameters[name]
            if saved and value is None:
                if not parameter["required"]:
                    continue
                if name not in public:
                    self.unsupported.append("The workflow has an unavailable hidden model input")
                elif parameters is not None:
                    raise ToolError(f"Missing required workflow parameter: {name}")
                continue
            related = []
            if field == "component_source" and self.nodes[node_id]["type"] == "wan_model_loader":
                # A source supplies this loader alone, even if another loader shares an encoder consumer.
                main = mains.get(self.connected.get((node_id, "model"), node_id))
                if main is not None:
                    related.append(main)
            elif mains and not is_main(parameter):
                # Only VAEs share a latent path with their main. Adapters stop at the consuming denoiser,
                # even when a separate refiner receives its latents.
                include_latents = ModelType.VAE in parameter["model_filters"]["type"]
                downstream = consumers(node_id, include_latents)
                related = [
                    main
                    for loader, main in mains.items()
                    if not downstream.isdisjoint(main_consumers(loader, include_latents))
                ]
            try:
                if parameter["input_schema"]["type"] == "array":
                    loras = _resolve_collection(value, parameter, related, saved)
                    if parameters is None:
                        parameter["input_schema"]["default"] = [
                            {"key": item.lora.key, "weight": item.weight} for item in loras
                        ]
                    else:
                        resolved[name] = [item.model_dump(mode="json") for item in loras]
                else:
                    vae_override = field == "component_source" and self.has_selection(node_id, "vae_model", parameters)
                    config = _resolve_reference(value, parameter, related, saved, vae_override=vae_override)
                    if is_main(parameter):
                        mains[node_id] = config
                    if parameters is None:
                        parameter["input_schema"]["default"] = {"key": config.key}
                    else:
                        resolved[name] = ModelIdentifierField.from_config(config).model_dump(mode="json")
                if parameters is None:
                    parameter["required"] = False
            except (ValueError, OverflowError) as error:
                if name not in public:
                    self.unsupported.append("The workflow has an unavailable hidden model input")
                elif parameters is None:
                    parameter["required"] = True
                    parameter["selection_error"] = "Saved model unavailable or incompatible. Choose an installed model."
                else:
                    raise ToolError(f"Invalid value for workflow parameter: {name}. {error}") from error
        self._check_loader_components(mains, public, parameters)
        if parameters is not None and self.unsupported:
            raise ToolError(self.unsupported[0])
        return resolved
