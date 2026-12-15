"""Abstract base class for user service."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from invokeai.app.services.users.users_common import (
    ClientStateTransfer,
    SingleUserWork,
    SingleUserWorkTransfer,
    UserCreateRequest,
    UserDTO,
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
                If False, any non-empty password is accepted.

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
    def update(self, user_id: str, changes: UserUpdateRequest, strict_password_checking: bool = True) -> UserDTO:
        """Update user.

        A username or email that `changes` clears is removed, if the account keeps the other.

        Args:
            user_id: The user ID
            changes: Fields to update
            strict_password_checking: If True (default), passwords must meet strength requirements.
                If False, any non-empty password is accepted.

        Returns:
            The updated user

        Raises:
            ValueError: If user not found, the change leaves the account without a username and an email, takes
                a username or email another account has, or (when strict) password is weak
            LastAdministratorError: If demoting or deactivating this user would leave the
                instance with no active administrator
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
    def authenticate(self, identifier: str, password: str) -> UserDTO | None:
        """Authenticate user credentials.

        Args:
            identifier: The username, or the email (an identifier with an `@` is an email)
            password: User password

        Returns:
            UserDTO if authentication successful, None otherwise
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
    def create_admin(self, user_data: UserCreateRequest, strict_password_checking: bool = True) -> UserDTO:
        """Create an admin user (for initial setup), and give it the work of single-user mode, saved interface state
        included, in the same transaction: if that fails, no administrator is created. While a job of the `system`
        account's is running, the administrator is created and the work stays with `system`.

        Args:
            user_data: User creation data
            strict_password_checking: If True (default), passwords must meet strength requirements.
                If False, any non-empty password is accepted.

        Returns:
            The created admin user

        Raises:
            ValueError: If admin already exists or (when strict) password is weak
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
    def get_admin_email(self) -> str | None:
        """Get the email address of the first active admin user.

        Returns:
            Email address of the first active admin, or None if no admin exists
        """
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
