"""Model-specific request options: validating a request's values against a model's catalog declarations, and writing
the result into a provider request body. See `ExternalModelOption` for the declaration."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, MutableMapping
from typing import Any

from invokeai.app.services.external_generation.errors import ExternalProviderCapabilityError
from invokeai.backend.model_manager.configs.external_api import ExternalModelOption, external_option_value_error


def resolve_provider_options(
    declared: Iterable[ExternalModelOption],
    provided: Mapping[str, Any] | None,
    *,
    model_name: str,
    has_image_inputs: bool,
    ignore_unknown: bool = False,
) -> dict[str, Any]:
    """The effective option values of a request: every declared option, from the request or else its default.

    Raises `ExternalProviderCapabilityError`, naming the option and the model, for an unknown key (unless
    `ignore_unknown`, which legacy callers use to pass options the model does not declare), a null on a non-nullable
    option, or a value of the wrong type, outside the enum or outside the range. Options that need an image input
    are left out when the request has none. A null value (nothing is sent) stays in the result as None.
    """
    options = list(declared)
    provided = provided or {}
    known = {option.key for option in options}
    unknown = [key for key in provided if key not in known]
    if unknown and not ignore_unknown:
        raise ExternalProviderCapabilityError(f"Unknown option '{unknown[0]}' for {model_name}")

    resolved: dict[str, Any] = {}
    for option in options:
        value = provided[option.key] if option.key in provided else option.default
        if option.type == "string" and _is_finite_number(value):
            # A connected number is a valid string input in the editor, so it is accepted here too.
            value = str(value)
        if value is None:
            if not option.nullable:
                raise ExternalProviderCapabilityError(f"Option '{option.key}' of {model_name} cannot be null")
        else:
            error = external_option_value_error(option, value)
            if error is not None:
                raise ExternalProviderCapabilityError(
                    f"Invalid value {value!r} for option '{option.key}' of {model_name}: {error}"
                )
        if option.requires_image_inputs and not has_image_inputs:
            continue
        if option.type == "number" and value is not None:
            value = float(value)
        resolved[option.key] = value
    return resolved


def _is_finite_number(value: Any) -> bool:
    # Any int has a text form; `math.isfinite` would overflow on one too large for a float.
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def _is_omitted(value: Any, omitted: Any) -> bool:
    """Whether `value` equals an `omit_values` entry. Numbers compare by value (0 and 0.0 are the same); a boolean
    only equals a boolean."""
    if isinstance(value, bool) or isinstance(omitted, bool):
        return isinstance(value, bool) and isinstance(omitted, bool) and value == omitted
    return value == omitted


def write_request_options(
    body: MutableMapping[str, Any],
    declared: Iterable[ExternalModelOption],
    values: Mapping[str, Any] | None,
    *,
    form: bool = False,
) -> None:
    """Writes each declared option that has a value into the request body at its `request_field`.

    Null values and the option's `omit_values` are not sent; an enum value is sent as its `request_values` entry when
    it has one. A JSON body (`form=False`) nests a dotted path as objects. A multipart form body is flat: the path
    becomes the field name `a[b]`, and booleans are sent as `true` / `false`.

    Call it after the protocol wrote its own fields: an option never replaces a value the protocol set, and its path
    never runs through one. Either raises `ExternalProviderCapabilityError` naming the option and its field, since
    the catalog declaration is at fault.
    """
    for option in declared:
        value = (values or {}).get(option.key)
        if value is None or any(_is_omitted(value, omitted) for omitted in option.omit_values or []):
            continue
        if option.request_values is not None and isinstance(value, str):
            value = option.request_values.get(value, value)
        path = option.request_field.split(".")
        conflict = f"Option '{option.key}' cannot be written to '{option.request_field}': "
        if form:
            first, *rest = path
            name = first + "".join(f"[{part}]" for part in rest)
            if name in body:
                raise ExternalProviderCapabilityError(f"{conflict}the request already sets it")
            body[name] = str(value).lower() if isinstance(value, bool) else value
            continue
        target: MutableMapping[str, Any] = body
        for part in path[:-1]:
            existing = target.setdefault(part, {})
            if not isinstance(existing, dict):
                raise ExternalProviderCapabilityError(f"{conflict}'{part}' is not an object in the request")
            target = existing
        if path[-1] in target:
            raise ExternalProviderCapabilityError(f"{conflict}the request already sets it")
        target[path[-1]] = value
