"""Common types and data models for user service."""

import string
import unicodedata
from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any, Literal, NamedTuple, Self

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

# The longest address SMTP carries (RFC 5321), and the longest email-validator accepts.
MAX_EMAIL_LENGTH = 254


def validate_email_with_special_domains(email: str) -> str:
    """Validate email address, allowing special-use domains like .local for testing.

    This validator first tries standard email validation using email-validator library.
    If it fails due to special-use domains (like .local, .test, .localhost), it performs
    a basic syntax check instead. This allows development/testing with non-routable domains
    while still catching actual typos and malformed emails.

    Args:
        email: The email address to validate

    Returns:
        The validated email address (lowercased)

    Raises:
        PydanticCustomError: If the email format is invalid
    """
    try:
        # Try standard email validation using email-validator
        from email_validator import EmailNotValidError, validate_email

        result = validate_email(email, check_deliverability=False)
        return result.normalized
    except EmailNotValidError as e:
        error_msg = str(e)

        # Check if the error is specifically about special-use/reserved domains or localhost
        if (
            "special-use" in error_msg.lower()
            or "reserved" in error_msg.lower()
            or "should have a period" in error_msg.lower()
        ):
            # Perform basic email syntax validation
            email = email.strip().lower()

            if "@" not in email:
                raise PydanticCustomError(
                    "value_error",
                    "Email address must contain an @ symbol",
                )

            local_part, domain = email.rsplit("@", 1)

            if not local_part or not domain:
                raise PydanticCustomError(
                    "value_error",
                    "Email address must have both local and domain parts",
                )

            # email-validator stops before its length check when it refuses the domain.
            if len(email) > MAX_EMAIL_LENGTH:
                raise PydanticCustomError(
                    "value_error",
                    f"Email address must be at most {MAX_EMAIL_LENGTH} characters",
                )

            # Allow localhost and domains with dots
            if domain == "localhost" or "." in domain:
                return email

            raise PydanticCustomError(
                "value_error",
                "Email domain must contain a dot or be 'localhost'",
            )
        else:
            # Re-raise other validation errors
            raise PydanticCustomError(
                "value_error",
                f"Invalid email address: {error_msg}",
            )


# SQL's `lower()` folds more than ASCII on MySQL and MariaDB, and ASCII only on SQLite: every comparison of emails folds
# ASCII only, so that an email means the same account on every backend.
_ASCII_FOLD = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def fold_email(email: str) -> str:
    """The email with ASCII letters lower-cased; the one definition of "the same email" for accounts and identities."""
    return email.translate(_ASCII_FOLD)


def emails_equal_ignoring_ascii_case(a: str, b: str) -> bool:
    return fold_email(a) == fold_email(b)


MAX_USERNAME_LENGTH = 64
NEEDS_IDENTIFIER_DETAIL = "An account needs a username or an email"
ACCOUNT_EXISTS_DETAIL = "A user with that username or email already exists"

_REFUSED_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
# Letters, numbers, punctuation and symbols: a name needs one, so that marks and spaces alone are no name.
_VISIBLE_CATEGORIES = frozenset("LNPS")
# The Default_Ignorable_Code_Points that are not in a refused category, and U+2800, which renders blank. U+3164 and
# U+FFA0 are not listed: NFKC maps both to U+1160, which is, and Unicode keeps decomposition mappings stable.
_INVISIBLE = (
    {0x034F, 0x2800}
    | set(range(0x115F, 0x1161))
    | set(range(0x17B4, 0x17B6))
    | set(range(0x180B, 0x180E))
    | {0x180F}
    | set(range(0xFE00, 0xFE10))
    | set(range(0xE0100, 0xE01F0))
)


def normalize_username(username: str) -> str:
    """The username as stored: normalized, and checked. Applied by the API, the CLIs and the service.

    Modelled on the PRECIS nickname profile. The text is NFKC-normalized (so `Ａdmin` is `Admin`, and `＠` is an `@`),
    every space separator becomes U+0020 and runs of spaces collapse to one, and the ends are trimmed. Case is kept;
    the unique key is `fold_case` of the result. It has 1 to 64 code points, at least one letter, number, punctuation
    mark or symbol, and no `@` (an identifier with an `@` is an email and any other a username, so a sign-in never
    matches both). Control, format, surrogate, private-use, unassigned and line or paragraph separator characters
    are refused, as are the characters that render as nothing (variation selectors, the Hangul fillers, U+2800).
    Confusable letters of other scripts (a Cyrillic `А` for a Latin `A`) are not detected.

    Raises:
        ValueError: If the username is not one.
    """
    username = unicodedata.normalize("NFKC", username.strip())
    if not username:
        raise ValueError("Username cannot be empty")
    if "@" in username:
        raise ValueError("Username cannot contain @")
    for character in username:
        if unicodedata.category(character) in _REFUSED_CATEGORIES or ord(character) in _INVISIBLE:
            raise ValueError("Username cannot contain control, invisible or unassigned characters")
    spaced = "".join(" " if unicodedata.category(character) == "Zs" else character for character in username)
    username = " ".join(part for part in spaced.split(" ") if part)
    if not any(unicodedata.category(character)[0] in _VISIBLE_CATEGORIES for character in username):
        raise ValueError("Username needs a letter, number, punctuation mark or symbol")
    if len(username) > MAX_USERNAME_LENGTH:
        raise ValueError(f"Username must be at most {MAX_USERNAME_LENGTH} characters")
    return username


def _reject_surrogates(value: Any) -> Any:
    """A lone surrogate cannot be encoded as UTF-8: it would fail in the database or the hash as a 500."""
    if isinstance(value, str) and any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        raise PydanticCustomError("value_error", "Text cannot contain unpaired surrogate characters")
    return value


def _optional_username(value: Any) -> Any:
    """A blank username is none; a username is normalized. The error is the 422 message as it stands."""
    value = _reject_surrogates(value)
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            return normalize_username(value)
        except ValueError as e:
            raise PydanticCustomError("value_error", str(e)) from e
    return value


def _optional_email(value: Any) -> Any:
    """A blank email is none; an email is validated."""
    value = _reject_surrogates(value)
    if isinstance(value, str):
        return validate_email_with_special_domains(value) if value.strip() else None
    return value


def _login_identifier(value: str) -> str:
    value = _reject_surrogates(value).strip()
    if not value:
        raise PydanticCustomError("value_error", "Identifier cannot be blank")
    return value


# Text from a request. A password is checked for surrogates only: it is hashed as it comes.
PlainText = Annotated[str, AfterValidator(_reject_surrogates)]
OptionalPlainText = Annotated[str | None, AfterValidator(_reject_surrogates)]
# Blank is none; anything else is a valid username or email, or a 422 with the reason.
OptionalUsername = Annotated[str | None, BeforeValidator(_optional_username)]
OptionalEmail = Annotated[str | None, BeforeValidator(_optional_email)]
LoginIdentifier = Annotated[str, AfterValidator(_login_identifier)]


class UserDTO(BaseModel):
    """User data transfer object."""

    user_id: str = Field(description="Unique user identifier")
    email: str | None = Field(default=None, description="User email address, if the account has one")
    username: str | None = Field(
        default=None,
        description="Username: the name the account signs in with and is shown under; unique ignoring case",
    )
    is_admin: bool = Field(default=False, description="Whether user has admin privileges")
    is_active: bool = Field(default=True, description="Whether user account is active")
    created_at: datetime = Field(description="When the user was created")
    updated_at: datetime = Field(description="When the user was last updated")
    last_login_at: datetime | None = Field(default=None, description="When user last logged in")
    token_epoch: int = Field(
        default=0, description="Revocation epoch; tokens minted before the current value are rejected"
    )
    has_password: bool = Field(
        default=False, description="Whether the account has a password; an account made at an external sign-in has none"
    )

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str | None) -> str | None:
        """Validate email address, allowing special-use domains."""
        return validate_email_with_special_domains(v) if v is not None else None


class UserCreateRequest(BaseModel):
    """Request to create a new user. The service refuses one with neither a username nor an email."""

    model_config = ConfigDict(extra="forbid")

    email: OptionalEmail = Field(default=None, description="User email address")
    username: OptionalUsername = Field(default=None, description="Username")
    password: OptionalPlainText = Field(default=None, description="User password; None creates an account without one")
    is_admin: bool = Field(default=False, description="Whether user should have admin privileges")


class UserUpdateRequest(BaseModel):
    """Request to update a user. None leaves a field as it is; a username or email is cleared with its `clear_` flag,
    which the service allows while the account keeps the other."""

    model_config = ConfigDict(extra="forbid")

    email: OptionalEmail = Field(default=None, description="New email address")
    username: OptionalUsername = Field(default=None, description="New username")
    clear_email: bool = Field(default=False, description="Remove the email address")
    clear_username: bool = Field(default=False, description="Remove the username")
    password: OptionalPlainText = Field(default=None, description="New password")
    is_admin: bool | None = Field(default=None, description="Whether user should have admin privileges")
    is_active: bool | None = Field(default=None, description="Whether user account should be active")

    @model_validator(mode="after")
    def not_set_and_cleared(self) -> Self:
        if self.clear_email and self.email is not None:
            raise ValueError("Cannot both set and clear the email")
        if self.clear_username and self.username is not None:
            raise ValueError("Cannot both set and clear the username")
        return self


LAST_ADMIN_DETAIL = "Cannot remove the last administrator"


class LastAdministratorError(ValueError):
    """Raised when a change would leave the instance with no active administrator.

    Subclasses :class:`ValueError` so that callers which already map service-layer
    ``ValueError`` to a 400 keep working unchanged.
    """


# Owner of everything that predates multiuser support (created by migration_27). Not a
# login account: it is seeded with an empty password hash, `UserService.verify_credentials`
# refuses it outright whatever the row holds, `resolve_authorized_user` refuses any token
# already carrying it, and it is hidden from the user list.
SYSTEM_USER_ID = "system"
SYSTEM_USER_PROTECTED_DETAIL = "The system user cannot be deleted, deactivated, promoted to administrator, renamed, or given a password, an email or an external identity"


class SingleUserWork(BaseModel):
    """Work the internal `system` account owns from single-user mode, by kind: what a transfer to an administrator
    would move, or moved."""

    projects: int = Field(default=0, description="Projects")
    project_workspaces: int = Field(default=0, description="Workspaces in projects")
    boards: int = Field(default=0, description="Boards")
    images: int = Field(default=0, description="Images")
    videos: int = Field(default=0, description="Videos")
    workflows: int = Field(default=0, description="Library workflows (not the bundled ones)")
    style_presets: int = Field(default=0, description="Prompt templates (not the bundled ones)")
    system_prompts: int = Field(default=0, description="System prompts (not the bundled ones)")
    wildcards: int = Field(default=0, description="Wildcards")
    fonts: int = Field(default=0, description="Private uploaded fonts")
    queue_items: int = Field(default=0, description="Queue items that are not running")


class SingleUserWorkConflicts(BaseModel):
    """Rows a transfer left with the `system` account because the administrator already uses their key."""

    wildcards: int = Field(default=0, description="Wildcards whose name the administrator already uses")
    fonts: int = Field(default=0, description="Private fonts the administrator already has, by content")


class SingleUserWorkTransfer(BaseModel):
    """What a transfer of single-user work moved, and what it left with `system` because of a conflict."""

    moved: SingleUserWork = Field(description="What moved to the administrator")
    skipped: SingleUserWorkConflicts = Field(description="What stayed with `system` because of a conflict")


class ClientStateTransfer(NamedTuple):
    """Saved interface state entries a transfer moved, and left because the target holds their key."""

    moved: int
    skipped: int


class CredentialsChangedError(ValueError):
    """Raised when an account's password or email changed between the check of its credentials and a change that
    relies on that check."""

    def __init__(self) -> None:
        super().__init__("Your password or email was changed meanwhile; nothing was saved. Sign in again.")


class UserNotFoundError(ValueError):
    """Raised when an operation names an account that does not exist.

    Subclasses :class:`ValueError` for the same reason as :class:`LastAdministratorError`.
    """


class IdentityNotFoundError(ValueError):
    """Raised when an account has no external identity with the given id."""


class IdentityAlreadyLinkedError(ValueError):
    """Raised when an external identity is linked to an account already. `owner_id` names that account (kept out of
    the message, which may reach a client)."""

    def __init__(self, owner_id: str | None = None) -> None:
        super().__init__("This identity is already linked to an account")
        self.owner_id = owner_id


class SystemUserProtectedError(ValueError):
    """Raised when a change would delete, disable, or weaponize the ``system`` account.

    Subclasses :class:`ValueError` for the same reason as
    :class:`LastAdministratorError`.
    """


# The `provider` of an identity the trusted auth proxy vouches for; an OIDC identity carries its issuer.
PROXY_PROVIDER = "proxy"


def trim_identity_value(value: str) -> str:
    """A provider's value as typed or sent, without surrounding spaces and tabs, HTTP's optional whitespace. Every
    other space is part of the value: `str.strip()` would make two ids one."""
    return value.strip(" \t")


class ExternalIdentity(BaseModel):
    """Who an external sign-in provider says the person is."""

    model_config = ConfigDict(frozen=True)

    provider: str = Field(description="PROXY_PROVIDER, or the OIDC issuer")
    subject: str = Field(description="The provider's stable id for the person; the normalized email in email mode")
    email: str | None = Field(default=None, description="Normalized email, or None when absent or invalid")
    email_verified: bool = Field(default=False, description="Whether the provider vouches for the email")
    name: str | None = Field(
        default=None, description="The name the provider reports; the new account's username if it is a free, valid one"
    )
    login_name: str | None = Field(
        default=None, description="The name the person signs in to the provider with, if it says one apart from `name`"
    )
    by_email: bool = Field(default=False, description="The email names the account; there is no identity row")


ExternalAuthorize = Callable[[str | None, str | None], None]
"""Called with `(user_id, email)` of the account an external sign-in is about to use, before anything is written.
`user_id` is None for an account that is about to be created. Raises to refuse the sign-in."""

ExternalSignInCode = Literal[
    "not_linked",
    "no_account",
    "email_missing",
    "no_identifier",
    "email_unverified",
    "email_conflict",
    "username_conflict",
    "inactive",
]


class ExternalSignInRefused(Exception):
    """An external sign-in that names no account it may sign in to."""

    def __init__(self, code: ExternalSignInCode, identity: ExternalIdentity) -> None:
        super().__init__(f"External sign-in refused: {code}")
        self.code = code
        self.identity = identity

    @property
    def can_link(self) -> bool:
        """Whether the person can link the identity to an account of theirs with its username or email and password."""
        return not self.identity.by_email and self.code != "inactive"


ExternalLinkCode = Literal["invalid_credentials", "inactive", "already_linked", "not_linkable"]


class ExternalLinkRefused(Exception):
    """A person's attempt to link an external identity to an account of theirs that failed."""

    def __init__(self, code: ExternalLinkCode) -> None:
        super().__init__(f"Linking the external identity was refused: {code}")
        self.code = code


class UserIdentityDTO(BaseModel):
    """An account's identity at an external sign-in provider."""

    identity_id: str
    user_id: str
    provider: str
    subject: str
    email: str | None = Field(default=None, description="The email the provider reported last")
    created_at: datetime
    last_login_at: datetime | None = None
