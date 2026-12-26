from __future__ import annotations

import functools
import time
from collections.abc import Callable
from logging import Logger
from typing import Any, ClassVar
from urllib.parse import quote, quote_plus, urljoin, urlsplit

import requests
from pydantic import BaseModel, ConfigDict

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.external_generation.credentials import base_url_problem, get_credentials
from invokeai.app.services.external_generation.errors import (
    ExternalProviderRateLimitError,
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_catalog_schema import CatalogProvider
from invokeai.app.services.external_generation.external_generation_base import ExternalProvider
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGenerationRequest,
    ExternalProviderStatus,
)
from invokeai.app.util.ssrf import build_guarded_session
from invokeai.backend.model_manager.configs.external_api import ExternalMaskFormat, ExternalModelCapabilities

_DEFAULT_PORTS = {"http": 80, "https": 443}


_RATE_LIMIT_DETAIL_CHARS = 500


def _provider_message(response: requests.Response) -> str:
    """What the provider said about an error: the `message` of its JSON error object (`error.message`, `message`, or
    `msg`, as each provider spells it), else the start of the body text."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        for holder in (error, body):
            if isinstance(holder, dict):
                for key in ("message", "msg"):
                    if isinstance(holder.get(key), str) and holder[key].strip():
                        return holder[key].strip()[:_RATE_LIMIT_DETAIL_CHARS]
        if isinstance(error, str) and error.strip():
            return error.strip()[:_RATE_LIMIT_DETAIL_CHARS]
    return (response.text or "").strip()[:_RATE_LIMIT_DETAIL_CHARS]


def _retry_after(response: requests.Response) -> float | None:
    """The seconds of a `Retry-After` header; None without one, or for the date form."""
    header = response.headers.get("Retry-After") or response.headers.get("retry-after")
    try:
        return float(header) if header else None
    except ValueError:
        return None


def rate_limit_error(label: str, response: requests.Response) -> ExternalProviderRateLimitError:
    """The error for an HTTP 429: the provider's own reason (a paused model or a spent quota is not a wait-and-retry
    case) and its `Retry-After`. The protocol's `generate` wrapper scrubs the API key from the message."""
    retry_after = _retry_after(response)
    message = f"{label} rate limit exceeded."
    message += f" Retry after {retry_after:.0f}s." if retry_after else " Please try again later."
    detail = _provider_message(response)
    if detail:
        message += f" Provider message: {detail}"
    return ExternalProviderRateLimitError(message, retry_after=retry_after)


class ExternalProtocolProfile(BaseModel):
    """Per-model settings of one protocol; the catalog stores them as `protocol_profile`."""

    model_config = ConfigDict(extra="forbid")


def _origin(url: str) -> tuple[str, str, int | None]:
    """Scheme, host and port of a URL, with the scheme's default port filled in. A URL that cannot be parsed has no
    origin, so it equals none."""
    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        return scheme, (parts.hostname or "").lower(), parts.port or _DEFAULT_PORTS.get(scheme)
    except ValueError:
        return "", "", None


def _drop_on_leaving(names: tuple[str, ...], origin: tuple[str, str, int | None]) -> Callable[..., None]:
    """A `requests` response hook that removes the headers `names` before a redirect leaves `origin`. `requests` drops
    only `Authorization` there. It runs for every hop, before the next request is copied from this one."""

    def hook(response: requests.Response, **_: Any) -> None:
        if response.is_redirect and _origin(urljoin(response.url, response.headers["location"])) != origin:
            for name in names:
                response.request.headers.pop(name, None)

    return hook


def _scrubbed(generate: Callable[..., Any]) -> Callable[..., Any]:
    """`generate` with the API key removed from the message of every provider error it raises. Whatever a provider
    answers (an error body that echoes the request line, a message that repeats its URL) ends up in the message, and
    from there in the queue item's error and the log."""

    @functools.wraps(generate)
    def wrapper(self: "ExternalProtocol", *args: Any, **kwargs: Any) -> Any:
        try:
            return generate(self, *args, **kwargs)
        except ExternalProviderRequestError as exc:
            exc.args = tuple(self._scrub(arg) if isinstance(arg, str) else arg for arg in exc.args)
            raise

    return wrapper


class ExternalProtocol(ExternalProvider):
    """A wire format. One instance serves one catalog provider; its API key and base URL come from the credentials
    the admin configured, its auth mode from the provider file (or this protocol's default).

    Everything that goes over the wire to the provider is built here: `_auth_for` is the one place that attaches the
    key, and it does so only for URLs on the origin of the provider's base URL."""

    protocol_id: ClassVar[str]
    Profile: ClassVar[type[ExternalProtocolProfile]] = ExternalProtocolProfile
    # How the key is sent when the provider file does not say: `bearer`, `header:<Name>`, `query:<Name>` or `none`.
    default_auth: ClassVar[str] = "bearer"
    # What this protocol can put on the wire: the `mask_format`s it sends, and which of `negative_prompt`, `steps`,
    # `guidance` and `strength`.
    mask_formats: ClassVar[frozenset[ExternalMaskFormat]] = frozenset()
    sampling_fields: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def unsupported_capabilities(
        cls, capabilities: ExternalModelCapabilities, profile: ExternalProtocolProfile | None
    ) -> list[str]:
        """The mask format and sampling fields of a catalog entry that this protocol would leave out of the request. The
        loader refuses such an entry: a mask that is not sent, say, lets the provider edit the whole image.
        `supports_seed` is not checked, although not every protocol sends a seed."""
        unsupported = [
            f"supports_{name}"
            for name in ("negative_prompt", "steps", "guidance", "strength")
            if getattr(capabilities, f"supports_{name}") and name not in cls.sampling_fields
        ]
        if capabilities.mask_format != "none" and capabilities.mask_format not in cls.mask_formats:
            unsupported.append(f"mask_format '{capabilities.mask_format}'")
        return unsupported

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "generate" in cls.__dict__:
            cls.generate = _scrubbed(cls.__dict__["generate"])  # type: ignore[method-assign]

    def __init__(self, app_config: InvokeAIAppConfig, logger: Logger, provider: CatalogProvider) -> None:
        super().__init__(app_config, logger)
        self.provider_id = provider.id
        self._provider = provider
        self._auth = provider.auth or self.default_auth

    def _api_key(self) -> str | None:
        return get_credentials(self._app_config, self.provider_id).api_key

    def _effective_base_url(self) -> str:
        """The configured base URL or the provider's default, without the path prefix. A configured URL is
        validated here too: it can come from an environment variable or a file, not only from the settings route."""
        configured = get_credentials(self._app_config, self.provider_id).base_url
        if not configured:
            if self._provider.base_url is None:
                raise ExternalProviderRequestError(
                    f"Provider '{self.provider_id}' needs a base URL: set it on its API key card"
                )
            return self._provider.base_url.rstrip("/")
        problem = base_url_problem(self._app_config, self.provider_id)
        if problem is not None:
            raise ExternalProviderRequestError(
                f"The base URL configured for provider '{self.provider_id}' is not allowed: {problem}"
            )
        return configured.strip().rstrip("/")

    def _base_url(self) -> str:
        """Where the provider's endpoints start: the effective base URL, then the provider's `path_prefix`."""
        return f"{self._effective_base_url()}{self._provider.path_prefix or ''}"

    def _base_url_missing(self) -> bool:
        """Whether the provider has no default base URL and the admin has not set one."""
        return self._provider.base_url is None and not get_credentials(self._app_config, self.provider_id).base_url

    def is_configured(self) -> bool:
        return not self._base_url_missing() and (self._auth == "none" or bool(self._api_key()))

    def get_status(self) -> ExternalProviderStatus:
        if self._base_url_missing():
            return ExternalProviderStatus(
                provider_id=self.provider_id, configured=False, message="The base URL is not set"
            )
        return super().get_status()

    def _ensure_configured(self, label: str) -> None:
        if self._base_url_missing():
            raise ExternalProviderRequestError(f"{label} needs a base URL: set it on its API key card")
        if not self.is_configured():
            raise ExternalProviderRequestError(f"{label} API key is not configured")

    def _auth_for(self, url: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
        """Keyword arguments (`headers`, `params` and `hooks`, each only when there are any) for a request to `url`.

        The provider's fixed headers and query parameters and its API key are added only when `url` has the scheme,
        host and port of the effective base URL. For any other URL (a result or poll URL the provider's response
        named, say) nothing of the provider's is sent, only `headers`.

        A key in a custom header or the query would travel on with a redirect to another host (`requests` drops only
        `Authorization` there), so those requests do not follow redirects. The fixed headers are removed from a
        redirect that leaves the origin.
        """
        merged = dict(headers or {})
        params: dict[str, str] = {}
        extra: dict[str, Any] = {}
        origin = _origin(self._effective_base_url())
        if _origin(url) == origin:
            merged.update(self._provider.extra_headers or {})
            if self._provider.extra_headers:
                extra["hooks"] = {"response": _drop_on_leaving(tuple(self._provider.extra_headers), origin)}
            params.update(self._provider.extra_query or {})
            key = self._api_key()
            if key and self._auth != "none":
                if self._auth == "bearer":
                    merged["Authorization"] = f"Bearer {key}"
                else:
                    extra["allow_redirects"] = False
                    if self._auth.startswith("header:"):
                        merged[self._auth.removeprefix("header:")] = key
                    else:
                        params[self._auth.removeprefix("query:")] = key
        return {**({"headers": merged} if merged else {}), **({"params": params} if params else {}), **extra}

    def _scrub(self, error: object) -> str:
        """The text of an error, or a string, without the API key. A transport error carries the URL, and a provider
        can echo the request line in an error body, so a key sent in the query would otherwise be shown."""
        text = str(error)
        key = self._api_key()
        if key:
            for form in (key, quote(key, safe=""), quote_plus(key)):
                text = text.replace(form, "***")
        return text

    def _post(self, url: str, *, headers: dict[str, str] | None = None, **kwargs: Any) -> requests.Response:
        """POST to a URL of the provider's API with its credentials. A transport error is raised without the key."""
        try:
            response = requests.post(url, **kwargs, **self._auth_for(url, headers))
        except requests.RequestException as exc:
            raise ExternalProviderRequestError(
                f"Request to provider '{self.provider_id}' failed: {self._scrub(exc)}"
            ) from None
        self._refuse_redirect(response)
        return response

    def _refuse_redirect(self, response: requests.Response) -> None:
        """An answer that is still a redirect (one that was not followed, or had nowhere to go) is an error."""
        if 300 <= response.status_code < 400:
            raise ExternalProviderRequestError(
                f"Provider '{self.provider_id}' answered with a redirect, "
                "which is not followed for requests that carry its key"
            )

    def _get(self, url: str, *, headers: dict[str, str] | None = None, timeout: float) -> requests.Response:
        """GET a URL of the provider's API. A URL on another origin is fetched without the provider's credentials,
        through the guarded session that refuses private addresses."""
        auth = self._auth_for(url, headers)
        if _origin(url) == _origin(self._effective_base_url()):
            response = requests.get(url, timeout=timeout, **auth)
            self._refuse_redirect(response)
            return response
        with build_guarded_session() as session:
            return session.get(url, timeout=timeout, **auth)

    def _get_job_status(
        self,
        url: str,
        *,
        job: str,
        headers: dict[str, str],
        timeout: float,
        interval: float,
        deadline: float,
    ) -> requests.Response:
        """One status answer about a job the provider has accepted, and will bill. A 429, a 5xx or a transport error
        only delays the next attempt, until `deadline` (on `time.monotonic`). This never raises
        `ExternalProviderRateLimitError`: the generation service answers that by submitting the job again. `job` names
        the provider's job ID in every error."""
        while True:
            delay = interval
            try:
                response = self._get(url, headers=headers, timeout=timeout)
            except (
                requests.exceptions.MissingSchema,
                requests.exceptions.InvalidSchema,
                requests.exceptions.InvalidURL,
            ) as exc:
                # The URL itself is unusable, so asking again cannot help.
                raise ExternalProviderRequestError(f"{job}: invalid status URL: {self._scrub(exc)}") from None
            except requests.RequestException as exc:
                problem = self._scrub(exc)
            except ExternalProviderRequestError as exc:
                raise ExternalProviderRequestError(f"{job}: {exc}") from None
            else:
                if response.status_code != 429 and response.status_code < 500:
                    return response
                problem = f"status {response.status_code} {_provider_message(response)}".rstrip()
                delay = max(interval, _retry_after(response) or 0)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ExternalProviderRequestError(f"{job} timed out; the last status request failed: {problem}")
            self._logger.warning("%s: status request failed, asking again: %s", job, self._scrub(problem))
            time.sleep(min(delay, remaining))

    def _profile(self, request: ExternalGenerationRequest) -> Any:
        """The model's catalog profile (an instance of this protocol's `Profile`), or the defaults for a model without one."""
        profile = request.protocol_profile
        return profile if isinstance(profile, self.Profile) else self.Profile()
