"""Common types and data models for user service."""

from datetime import datetime

from pydantic import BaseModel, Field, field_validator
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

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        """Validate email address, allowing special-use domains."""
        return validate_email_with_special_domains(v)


class UserCreateRequest(BaseModel):
    """Request to create a new user."""

    email: str = Field(description="User email address")
    display_name: str | None = Field(default=None, description="Display name")
    password: str = Field(description="User password")
    is_admin: bool = Field(default=False, description="Whether user should have admin privileges")

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        """Validate email address, allowing special-use domains."""
        return validate_email_with_special_domains(v)


class UserUpdateRequest(BaseModel):
    """Request to update a user."""

    display_name: str | None = Field(default=None, description="Display name")
    password: str | None = Field(default=None, description="New password")
    is_admin: bool | None = Field(default=None, description="Whether user should have admin privileges")
    is_active: bool | None = Field(default=None, description="Whether user account should be active")


LAST_ADMIN_DETAIL = "Cannot remove the last administrator"


class LastAdministratorError(ValueError):
    """Raised when a change would leave the instance with no active administrator.

    Subclasses :class:`ValueError` so that callers which already map service-layer
    ``ValueError`` to a 400 keep working unchanged.
    """


# Owner of everything that predates multiuser support (created by migration_27). Not a
# login account: it is seeded with an empty password hash, `UserService.authenticate`
# refuses it outright whatever the row holds, `resolve_authorized_user` refuses any token
# already carrying it, and it is hidden from the user list.
SYSTEM_USER_ID = "system"
SYSTEM_USER_PROTECTED_DETAIL = (
    "The system user cannot be deleted, deactivated, promoted to administrator, or given a password"
)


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
    client_state: int = Field(default=0, description="Saved interface state entries")
    queue_items: int = Field(default=0, description="Queue items that are not running")


class SingleUserWorkConflicts(BaseModel):
    """Rows a transfer left with the `system` account because the administrator already uses their key."""

    project_workspaces: int = Field(default=0, description="Workspaces in projects where the administrator has one")
    wildcards: int = Field(default=0, description="Wildcards whose name the administrator already uses")
    fonts: int = Field(default=0, description="Private fonts the administrator already has, by content")
    client_state: int = Field(default=0, description="Interface state entries whose key the administrator already has")


class SingleUserWorkTransfer(BaseModel):
    """What a transfer of single-user work moved, and what it left with `system` because of a conflict."""

    moved: SingleUserWork = Field(description="What moved to the administrator")
    skipped: SingleUserWorkConflicts = Field(description="What stayed with `system` because of a conflict")


class SystemUserProtectedError(ValueError):
    """Raised when a change would delete, disable, or weaponize the ``system`` account.

    Subclasses :class:`ValueError` for the same reason as
    :class:`LastAdministratorError`.
    """
