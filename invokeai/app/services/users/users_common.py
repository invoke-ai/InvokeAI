"""Common types and data models for user service."""

import string
from collections.abc import Callable
from datetime import datetime
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, field_validator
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


class UserDTO(BaseModel):
    """User data transfer object."""

    user_id: str = Field(description="Unique user identifier")
    email: str = Field(description="User email address")
    display_name: str | None = Field(default=None, description="Display name")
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
    def validate_email(cls, v: str) -> str:
        """Validate email address, allowing special-use domains."""
        return validate_email_with_special_domains(v)


class UserCreateRequest(BaseModel):
    """Request to create a new user."""

    email: str = Field(description="User email address")
    display_name: str | None = Field(default=None, description="Display name")
    password: str | None = Field(default=None, description="User password; None creates an account without one")
    is_admin: bool = Field(default=False, description="Whether user should have admin privileges")

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        """Validate email address, allowing special-use domains."""
        return validate_email_with_special_domains(v)


class UserUpdateRequest(BaseModel):
    """Request to update a user."""

    email: str | None = Field(default=None, description="New email address")
    display_name: str | None = Field(default=None, description="Display name")
    password: str | None = Field(default=None, description="New password")
    is_admin: bool | None = Field(default=None, description="Whether user should have admin privileges")
    is_active: bool | None = Field(default=None, description="Whether user account should be active")

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str | None) -> str | None:
        """Validate email address, allowing special-use domains."""
        return validate_email_with_special_domains(v) if v is not None else None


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
SYSTEM_USER_PROTECTED_DETAIL = "The system user cannot be deleted, deactivated, promoted to administrator, given a password, an email or an external identity"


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


class ExternalIdentity(BaseModel):
    """Who an external sign-in provider says the person is."""

    model_config = ConfigDict(frozen=True)

    provider: str = Field(description="PROXY_PROVIDER, or the OIDC issuer")
    subject: str = Field(description="The provider's stable id for the person; the normalized email in email mode")
    email: str | None = Field(default=None, description="Normalized email, or None when absent or invalid")
    email_verified: bool = Field(default=False, description="Whether the provider vouches for the email")
    display_name: str | None = Field(default=None, description="Display name for a new account")
    by_email: bool = Field(default=False, description="The email names the account; there is no identity row")


ExternalAuthorize = Callable[[str | None, str], None]
"""Called with `(user_id, email)` of the account an external sign-in is about to use, before anything is written.
`user_id` is None for an account that is about to be created. Raises to refuse the sign-in."""

ExternalSignInCode = Literal[
    "not_linked", "no_account", "email_missing", "email_unverified", "email_conflict", "inactive"
]


class ExternalSignInRefused(Exception):
    """An external sign-in that names no account it may sign in to."""

    def __init__(self, code: ExternalSignInCode, identity: ExternalIdentity) -> None:
        super().__init__(f"External sign-in refused: {code}")
        self.code = code
        self.identity = identity

    @property
    def can_link(self) -> bool:
        """Whether the person can link the identity to an account of theirs with its email and password."""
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
