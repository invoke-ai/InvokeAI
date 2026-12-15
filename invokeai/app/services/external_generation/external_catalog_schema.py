"""The file format of a bundled external provider catalog (`catalog/<provider_id>.json`).

One file describes one provider instance and the models it offers: `{"schema_version", "provider", "models"}`, plus an
optional `"$schema"` and a `"revision"`. A file may instead carry only `models` for a provider that another file
defines; it then names the provider in a file-level `provider_id`, or per model. The provider names a wire-format
protocol; the per-model protocol quirks live in `protocol_profile`, which that protocol validates. The loader validates
the provider and every model on its own, so one bad model never takes the others down.
"""

import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from invokeai.backend.model_manager.configs.external_api import (
    ExternalApiModelDefaultSettings,
    ExternalModelCapabilities,
    ExternalModelPanelSchema,
)

SUPPORTED_SCHEMA_VERSION = 2

# `http` is for servers on the admin's own machine or network, such as a local OpenAI-compatible server.
_LOCAL_SUFFIXES = (".lan", ".local", ".internal", ".home.arpa")
_PROVIDER_ID = re.compile(r"^[a-z0-9]+(?:[_-][a-z0-9]+)*$")
_HEADER_NAME = r"[A-Za-z0-9!#$%&'*+.^_`|~-]+"
_AUTH = re.compile(rf"^(?:bearer|none|header:{_HEADER_NAME}|query:[A-Za-z0-9._~-]+)$")
_PATH_PREFIX = re.compile(r"^/[A-Za-z0-9._~/-]*$")


def _is_private_host(host: str) -> bool:
    """Whether a host is on the machine or a private network: loopback, private and link-local addresses, a name
    without a dot, or a name ending in `.lan`, `.local`, `.internal` or `.home.arpa`."""
    name = host.lower().rstrip(".")
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        address = None
    if address is None and re.fullmatch(r"[0-9a-fx.]+", name):
        # `2130706433`, `0x7f000001` and `127.1` are numeric spellings of an IPv4 address, which a resolver accepts
        try:
            address = ipaddress.IPv4Address(socket.inet_aton(name))
        except OSError:
            address = None
    if address is None:
        return name == "localhost" or "." not in name or name.endswith(_LOCAL_SUFFIXES)
    return address.is_loopback or address.is_private or address.is_link_local


def validate_base_url(value: str) -> str:
    """The URL of an API base, or `ValueError` saying what is wrong with it.

    It must be absolute and `https`. `http` is allowed for hosts on the machine or a private network: `localhost`,
    loopback, private and link-local addresses, names without a dot, and names ending in `.lan`, `.local`,
    `.internal` or `.home.arpa`. A query, a fragment or credentials in the URL are refused: the provider's key is
    sent separately, and only to this origin.
    """
    url = value.strip()
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError on a malformed port
    except ValueError as exc:
        raise ValueError("the base URL is not a valid URL") from exc
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("the base URL must be an absolute https:// URL")
    if "@" in parts.netloc:
        raise ValueError("the base URL must not contain a user name or password")
    if "?" in url or "#" in url:
        raise ValueError("the base URL must not contain a query or fragment")
    if parts.scheme == "http" and not _is_private_host(parts.hostname):
        raise ValueError(
            "http:// is only allowed for hosts on this machine or a private network (localhost, private addresses, "
            "names without a dot, .lan, .local, .internal, .home.arpa); use https://"
        )
    return url


class CatalogProvider(BaseModel):
    id: str = Field(
        min_length=1,
        description="Provider ID, as in `external://<id>/<model id>`: lower case letters and digits, separated by `-` or `_`",
    )
    name: str = Field(min_length=1)
    description: str | None = Field(default=None, description="One line about the provider, shown beside its API key")
    protocol: str = Field(min_length=1, description="ID of the protocol class that speaks to this provider")
    base_url: str | None = Field(
        default=None,
        min_length=1,
        description="Default API base URL; a configured base URL overrides it. Omit it for a provider that has no "
        "shared endpoint (one URL per customer): the admin must then set the base URL, and the file needs "
        "`schema_version` 2, so that an Invoke that reads only version 1 refuses it. An absolute `https://` URL without "
        "query, fragment or credentials (`http://` only for hosts on this machine or a private network: localhost, "
        "loopback, private and link-local addresses, names without a dot, and names ending in `.lan`, `.local`, "
        "`.internal` or `.home.arpa`).",
    )
    auth: str | None = Field(
        default=None,
        description="How the API key is sent: `bearer` (Authorization header), `header:<Name>`, `query:<Name>` or "
        "`none` (no key needed). Omitted: the protocol's default. The key goes only to the base URL's origin.",
    )
    extra_headers: dict[str, str] | None = Field(
        default=None, description="Fixed headers sent with every request to the base URL's origin. Never a secret."
    )
    extra_query: dict[str, str] | None = Field(
        default=None, description="Fixed query parameters of every request to the base URL's origin. Never a secret."
    )
    path_prefix: str | None = Field(
        default=None, description="Path joined after the base URL before every endpoint, e.g. `/v1`"
    )
    min_invoke_version: str | None = Field(default=None, description="Oldest Invoke that can use this provider")
    option_sets: dict[str, list[Any]] | None = Field(
        default=None,
        description="Named lists of model options that models refer to by name. Each set is validated when a model "
        "uses it, so one bad set only takes its models down.",
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not _PROVIDER_ID.fullmatch(value):
            raise ValueError("must be lower case letters and digits, separated by single '-' or '_'")
        return value

    @field_validator("base_url")
    @classmethod
    def _check_base_url(cls, value: str | None) -> str | None:
        return None if value is None else validate_base_url(value)

    @field_validator("auth")
    @classmethod
    def _check_auth(cls, value: str | None) -> str | None:
        if value is not None and not _AUTH.fullmatch(value):
            raise ValueError("must be 'bearer', 'none', 'header:<Name>' or 'query:<Name>'")
        return value

    @field_validator("extra_headers")
    @classmethod
    def _check_extra_headers(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        for name in value or {}:
            if not re.fullmatch(_HEADER_NAME, name):
                raise ValueError(f"'{name}' is not a valid header name")
        return value

    @field_validator("path_prefix")
    @classmethod
    def _check_path_prefix(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _PATH_PREFIX.fullmatch(value):
            raise ValueError("must start with '/' and contain only path characters")
        return value.rstrip("/") or None


class CatalogModel(BaseModel):
    provider_id: str | None = Field(
        default=None,
        description="The provider of this model, in a file that has no `provider` block of its own and no file-level "
        "`provider_id`",
    )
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

    @model_validator(mode="after")
    def _check_capabilities(self) -> "CatalogModel":
        """Combinations of capabilities that cannot work. They are checked here, not on `ExternalModelCapabilities`,
        which stored records parse too."""
        capabilities = self.capabilities
        if "inpaint" in capabilities.modes and capabilities.mask_format == "none":
            raise ValueError("capabilities: a model with the 'inpaint' mode needs a mask_format of 'alpha' or 'binary'")
        minimum, maximum = capabilities.min_input_images, capabilities.max_reference_images
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                f"capabilities: min_input_images ({minimum}) is more than max_reference_images ({maximum})"
            )
        return self


class CatalogFile(BaseModel):
    """A whole provider file, as the JSON Schema for editors and the catalog repository's checks describe it.

    The loader reads files by hand so that one bad model never takes the others down; this model is the strict form of
    the same format. `protocol_profile` stays an open object here: each protocol validates its own.
    """

    json_schema: str | None = Field(
        default=None, alias="$schema", description="The URL of this schema; editors use it for completion"
    )
    schema_version: int = Field(
        ge=1, description="Version of the file format. A file with a version newer than Invoke reads is not loaded."
    )
    revision: int | None = Field(
        default=None,
        ge=1,
        description="Version of this file's content, raised by one with every change. Official files carry it: an "
        "update replaces an installed official file only when its revision is higher. Own files may omit it.",
    )
    provider: CatalogProvider | None = Field(
        default=None, description="The provider this file defines. Omit it in a file that only adds models."
    )
    provider_id: str | None = Field(
        default=None,
        description="The provider the models of a file without a `provider` block belong to, unless a model names "
        "another",
    )
    models: list[CatalogModel]

    model_config = ConfigDict(extra="forbid", populate_by_name=True)
