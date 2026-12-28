"""Abstract base class for user service."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from invokeai.app.services.users.users_common import (
    ClientStateTransfer,
    ExternalAuthorize,
    ExternalIdentity,
    SingleUserWork,
    SingleUserWorkTransfer,
    UserCreateRequest,
    UserDTO,
    UserIdentityDTO,
    UserUpdateRequest,
)


class UserServiceBase(ABC):
    """High-level service for user management."""

    @abstractmethod
    def create(self, user_data: UserCreateRequest, strict_password_checking: bool = True) -> UserDTO:
        """Create a new user.

        Args:
            user_data: User creation data
            strict_password_checking: If True (default), passwords must meet strength requirements.
                If False, any non-empty password is accepted. A request without a password creates an
                account without one, which signs in only through an external provider.

        Returns:
            The created user

        Raises:
            ValueError: If neither username nor email is given, either already exists, or (when strict) password is weak
        """
        pass

    @abstractmethod
    def get(self, user_id: str) -> UserDTO | None:
        """Get user by ID.

        Args:
            user_id: The user ID

        Returns:
            UserDTO if found, None otherwise
        """
        pass

    @abstractmethod
    def get_many(self, user_ids: Sequence[str]) -> dict[str, UserDTO]:
        """Get several users at once.

        Args:
            user_ids: The user IDs to look up. Duplicates are collapsed.

        Returns:
            A dict keyed by user_id; ids with no matching user are absent.
        """
        pass

    @abstractmethod
    def get_by_email(self, email: str) -> UserDTO | None:
        """Get user by email.

        Args:
            email: The email address, normalized the way a stored one is; an invalid one finds nothing

        Returns:
            UserDTO if found, None otherwise
        """
        pass

    @abstractmethod
    def get_by_username(self, username: str) -> UserDTO | None:
        """Get user by username, ignoring case.

        Args:
            username: The username, normalized the way a stored one is; an invalid one finds nothing

        Returns:
            UserDTO if found, None otherwise
        """
        pass

    @abstractmethod
    def update(
        self,
        user_id: str,
        changes: UserUpdateRequest,
        strict_password_checking: bool = True,
        expected_token_epoch: int | None = None,
    ) -> UserDTO:
        """Update user.

        A username or email that `changes` clears is removed, if the account keeps the other.

        Args:
            user_id: The user ID
            changes: Fields to update
            strict_password_checking: If True (default), passwords must meet strength requirements.
                If False, any non-empty password is accepted.
            expected_token_epoch: The account's token epoch when the caller checked its credentials; the change is
                refused if a password or email change has raised it since

        A new email is normalized, and raises the account's token epoch like a new password.

        Returns:
            The updated user

        Raises:
            ValueError: If user not found, the change leaves the account without a username and an email, takes
                a username or email another account has, or (when strict) password is weak
            LastAdministratorError: If demoting or deactivating this user would leave the
                instance with no active administrator
            CredentialsChangedError: If the account's token epoch is not `expected_token_epoch`
        """
        pass

    @abstractmethod
    def delete(self, user_id: str) -> None:
        """Delete user.

        Args:
            user_id: The user ID

        Raises:
            ValueError: If user not found
            LastAdministratorError: If deleting this user would leave the instance with no
                active administrator
        """
        pass

    @abstractmethod
    def verify_credentials(self, identifier: str, password: str) -> UserDTO | None:
        """Check credentials; record no login (`record_login` does, once the caller has accepted the sign-in).

        Args:
            identifier: The username, or the email (an identifier with an `@` is an email)
            password: User password

        Returns:
            UserDTO if the credentials are valid, None otherwise (unknown identifier, wrong password, the `system`
            account, or an account without a password)
        """
        pass

    @abstractmethod
    def record_login(self, user: UserDTO) -> UserDTO:
        """Record a sign-in of the account now.

        Args:
            user: The account as `verify_credentials` returned it

        Returns:
            `user` with its new `last_login_at`; nothing else is read again, so that a session minted from it does not
            outlive a password reset that committed during the check
        """
        pass

    @abstractmethod
    def verify_password(self, user_id: str, password: str) -> bool:
        """Whether `password` is this account's password. No login is recorded.

        Args:
            user_id: The user ID
            password: The password to check

        Returns:
            True if it matches; False if not, or for an unknown account or the `system` account
        """
        pass

    @abstractmethod
    def has_admin(self) -> bool:
        """Check if any admin user exists.

        Returns:
            True if at least one admin user exists, False otherwise
        """
        pass

    @abstractmethod
    def create_admin(
        self,
        user_data: UserCreateRequest,
        strict_password_checking: bool = True,
        link: ExternalIdentity | None = None,
    ) -> UserDTO:
        """Create an admin user (for initial setup), and give it the work of single-user mode, saved interface state
        included, in the same transaction: if that fails, no administrator is created. While a job of the `system`
        account's is running, the administrator is created and the work stays with `system`.

        Args:
            user_data: User creation data
            strict_password_checking: If True (default), passwords must meet strength requirements.
                If False, any non-empty password is accepted.
            link: An external identity (never one that names the account by its email) to link to the administrator
                in the same transaction.

        Returns:
            The created admin user

        Raises:
            ValueError: If admin already exists, there is no password, the identity is linked already, or (when
                strict) the password is weak
        """
        pass

    @abstractmethod
    def list_users(self, limit: int = 100, offset: int = 0) -> list[UserDTO]:
        """List all users.

        Args:
            limit: Maximum number of users to return
            offset: Number of users to skip

        Returns:
            List of users
        """
        pass

    @abstractmethod
    def get_first_admin(self) -> UserDTO | None:
        """The first active administrator, by creation; None if there is none."""
        pass

    @abstractmethod
    def has_single_user_work(self) -> bool:
        """Whether work made in single-user mode exists that no signed-in account sees.

        Returns:
            True if the internal `system` account owns work a transfer would move
        """
        pass

    @abstractmethod
    def single_user_work(self, admin_id: str) -> SingleUserWork:
        """What `transfer_single_user_work` would move to this administrator, by kind."""
        pass

    @abstractmethod
    def transfer_single_user_work(
        self, admin_id: str, with_client_state: bool = False
    ) -> tuple[SingleUserWorkTransfer, ClientStateTransfer]:
        """Move the work the internal `system` account owns from single-user mode to this administrator.

        Saved interface state moves only `with_client_state` (the CLI): an open tab of the administrator's rewrites
        it. Bundled content every account sees stays with `system`, as do rows whose per-account
        key the administrator already uses (reported as skipped), and finished queue items of a running tree.
        Repeating it moves only what is new.

        Raises:
            PermissionError: If the account is not an active administrator
            ValueError: If a job of `system`'s is running, or the administrator wrote a conflicting row meanwhile;
                nothing moved
        """
        pass

    @abstractmethod
    def return_work_to_single_user(self, user_id: str) -> tuple[SingleUserWorkTransfer, ClientStateTransfer]:
        """Move an account's work, saved interface state included, to the internal `system` account, so that
        single-user mode lists it again: the reverse of `transfer_single_user_work`, by the same rules. A row whose
        per-account key `system` already holds stays with the account (reported as skipped).

        Raises:
            ValueError: If there is no such account, it has queued or running jobs, or the account wrote a
                conflicting row meanwhile; nothing moved
        """
        pass

    @abstractmethod
    def count_admins(self) -> int:
        """Count active admin users.

        Returns:
            The number of active admin users
        """
        pass

    @abstractmethod
    def sign_in_external(
        self, identity: ExternalIdentity, *, auto_create: bool, authorize: ExternalAuthorize | None = None
    ) -> UserDTO:
        """Resolve an external identity to the account it signs in to, and record the login.

        An identity that names its account by email (`by_email`) matches `users.email` ignoring ASCII case. Any
        other is matched through its linked identity; it is never linked to an existing account automatically. With
        `auto_create`, an identity that has no account gets one: no password, never an administrator. Its
        username is the identity's `name` if that is a valid username that no account has (ignoring case), and
        none otherwise; a later sign-in never changes it. An ID-mode identity with neither a usable email nor such
        a name is refused (`no_identifier`); an email-mode one without a usable email, `email_missing`. An ID-mode
        identity with an email is refused when the email is not verified (`email_unverified`) or an account has it
        (`email_conflict`). Such an identity is refused with `username_conflict` when its subject, name or login name is
        the username of an account that has a password and no identity of this provider.

        `authorize` runs once the account is resolved (or before it is created) and before anything is written; what it
        raises propagates and nothing is recorded.

        Raises:
            ExternalSignInRefused: If no account can be signed in to; its `code` says why
        """
        pass

    @abstractmethod
    def link_external(
        self, identity: ExternalIdentity, identifier: str, password: str, *, authorize: ExternalAuthorize | None = None
    ) -> UserDTO:
        """Link an external identity to the account that these credentials sign in to, and record the login.
        Linking it again to the same account succeeds. `authorize` runs after the credentials are
        verified and before anything is written.

        Raises:
            ExternalLinkRefused: If the credentials are wrong, the account is inactive, the identity is linked to
                another account, or the identity names its account by email
        """
        pass

    @abstractmethod
    def identity_owner(self, provider: str, subject: str) -> str | None:
        """The account an external identity is linked to."""
        pass

    @abstractmethod
    def list_identities(self, user_id: str) -> list[UserIdentityDTO]:
        """The account's external identities, oldest first."""
        pass

    @abstractmethod
    def link_identity(self, user_id: str, provider: str, subject: str, email: str | None = None) -> UserIdentityDTO:
        """Link an external identity to an account (an administrator's tool).

        Raises:
            UserNotFoundError: If there is no such account
            IdentityAlreadyLinkedError: If the identity is linked already (to any account); names the owner
            ValueError: If the provider or subject is empty or too long
            SystemUserProtectedError: If the account is `system`
        """
        pass

    @abstractmethod
    def unlink_identity(self, user_id: str, identity_id: str) -> None:
        """Remove one of the account's external identities, and revoke the account's tokens. The caller announces
        the change to the account's open sessions.

        Raises:
            IdentityNotFoundError: If the account has no such identity
        """
        pass
