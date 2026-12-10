"""The file format of a bundled external provider catalog (`catalog/<provider_id>.json`).

One file describes one provider instance and the models it offers: `{"schema_version", "provider", "models"}`, plus an
optional `"$schema"`. The provider names a wire-format protocol; the per-model protocol quirks live in
`protocol_profile`, which that protocol validates. The loader validates the provider and every model on its own, so
one bad model never takes the others down.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from invokeai.backend.model_manager.configs.external_api import (
    ExternalApiModelDefaultSettings,
    ExternalModelCapabilities,
    ExternalModelPanelSchema,
)

SUPPORTED_SCHEMA_VERSION = 1


class CatalogProvider(BaseModel):
    id: str = Field(min_length=1, description="Provider ID, as in `external://<id>/<model id>`")
    name: str = Field(min_length=1)
    protocol: str = Field(min_length=1, description="ID of the protocol class that speaks to this provider")
    base_url: str = Field(min_length=1, description="Default API base URL; a configured base URL overrides it")
    min_invoke_version: str | None = Field(default=None, description="Oldest Invoke that can use this provider")
    option_sets: dict[str, list[Any]] | None = Field(
        default=None,
        description="Named lists of model options that models refer to by name. Each set is validated when a model "
        "uses it, so one bad set only takes its models down.",
    )

    model_config = ConfigDict(extra="forbid")


class CatalogModel(BaseModel):
    provider_model_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str
    capabilities: ExternalModelCapabilities
    default_settings: ExternalApiModelDefaultSettings | None = None
    panel_schema: ExternalModelPanelSchema | None = None
    protocol_profile: dict[str, Any] | None = Field(
        default=None, description="Protocol-specific settings, validated by the provider's protocol"
    )
    options: str | list[Any] | None = Field(
        default=None,
        description="The model's request options: the name of a provider `option_sets` entry, or a list of options. "
        "Validated by the loader, so an invalid option only takes this model down.",
    )
    min_invoke_version: str | None = Field(default=None, description="Oldest Invoke that can use this model")

    model_config = ConfigDict(extra="forbid")
