"""Default implementation of the user service."""

from collections.abc import Sequence
from datetime import datetime, timezone
from uuid import uuid4

from invokeai.app.services.auth.password_utils import hash_password, validate_password_strength, verify_password
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import UniqueViolation
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.shared.database.queries.locks import DatabaseLock
from invokeai.app.services.users.users_base import UserServiceBase
from invokeai.app.services.users.users_common import (
    LAST_ADMIN_DETAIL,
    SYSTEM_USER_ID,
    SYSTEM_USER_PROTECTED_DETAIL,
    ClientStateTransfer,
    LastAdministratorError,
    SingleUserWork,
    SingleUserWorkTransfer,
    SystemUserProtectedError,
    UserCreateRequest,
    UserDTO,
    UserUpdateRequest,
)
from invokeai.backend.util.logging import InvokeAILogger

_logger = InvokeAILogger.get_logger()


class UserService(UserServiceBase):
    """User service on the application database."""

    def __init__(self, database: Database):
        self._queries = database.queries

    def create(self, user_data: UserCreateRequest, strict_password_checking: bool = True) -> UserDTO:
        """Create a new user."""
        return self._create(user_data, strict_password_checking=strict_password_checking, require_no_admin=False)

    def _create(
        self,
        user_data: UserCreateRequest,
        strict_password_checking: bool,
        require_no_admin: bool,
    ) -> UserDTO:
        """Insert a user, optionally conditional on no administrator existing yet.

        `require_no_admin` is checked in the transaction that inserts, so that the check and the write are one
        atomic step - see `create_admin` for why that matters.
        """
        # Validate password strength
        if strict_password_checking:
            is_valid, error_msg = validate_password_strength(user_data.password)
            if not is_valid:
                raise ValueError(error_msg)
        elif not user_data.password:
            raise ValueError("Password cannot be empty")

        # Check if email already exists
        if self._queries.users.get_by_email(user_data.email) is not None:
            raise ValueError(f"User with email {user_data.email} already exists")

        user_id = str(uuid4())
        # Hash before opening the transaction: hashing is deliberately slow, and on SQLite a transaction holds
        # the database's process-wide lock.
        password_hash = hash_password(user_data.password)

        def insert_user(q: Queries) -> tuple[UserDTO | None, SingleUserWorkTransfer | None, int]:
            if user_data.is_admin:
                # A setup that runs meanwhile waits here until this transaction ends, then counts its admin. Setup
                # also moves work, so it holds off enqueues as `transfer_single_user_work` does.
                admission = (DatabaseLock.SESSION_QUEUE_ADMISSION,) if require_no_admin else ()
                q.locks.acquire(DatabaseLock.ADMIN_ACCOUNTS, *admission)
                if require_no_admin and q.users.count_active_admins() > 0:
                    raise ValueError("Admin user already exists")
            try:
                q.users.insert(
                    user_id=user_id,
                    email=user_data.email,
                    display_name=user_data.display_name,
                    password_hash=password_hash,
                    is_admin=user_data.is_admin,
                )
            except UniqueViolation as e:
                raise ValueError(f"Failed to create user: {e}") from e
            # The first administrator receives the work of single-user mode with the account: a failed transfer
            # leaves no administrator, and setup open to try again. While a job of `system`'s runs, nothing moves:
            # the administrator is still created, and the Users page offers the work once the job is done. Interface
            # state moves regardless: no job reads it, and the Users page never moves it.
            if not require_no_admin:
                return q.users.get(user_id), None, 0
            client_state = q.users.transfer_client_state(SYSTEM_USER_ID, user_id).moved
            if q.users.queue_started(SYSTEM_USER_ID):
                return q.users.get(user_id), None, client_state
            transfer = q.users.transfer_work(SYSTEM_USER_ID, user_id)
            return q.users.get(user_id), transfer, client_state

        if require_no_admin:
            _logger.info("Creating the first administrator, who receives the work of single-user mode")
        user, transfer, client_state = self._queries.run(insert_user)
        if user is None:
            raise RuntimeError("Failed to retrieve created user")
        if transfer is not None:
            _log_transfer(transfer, SYSTEM_USER_ID, user.user_id, client_state)
        elif require_no_admin:
            _logger.warning(
                "A job from single-user mode is running, so its work stays with the system account for now. "
                "When it finishes, transfer the work from the Users page."
            )
        return user

    def get(self, user_id: str) -> UserDTO | None:
        """Get user by ID."""
        return self._queries.users.get(user_id)

    def get_many(self, user_ids: Sequence[str]) -> dict[str, UserDTO]:
        """Get users by ID, keyed by user_id. Unknown ids are absent from the result."""
        if not user_ids:
            return {}
        return self._queries.users.get_many(user_ids)

    def get_by_email(self, email: str) -> UserDTO | None:
        """Get user by email."""
        return self._queries.users.get_by_email(email)

    def update(self, user_id: str, changes: UserUpdateRequest, strict_password_checking: bool = True) -> UserDTO:
        """Update user."""
        # Check if user exists
        user = self.get(user_id)
        if user is None:
            raise ValueError(f"User {user_id} not found")

        self._assert_system_user_protected(
            user_id, is_admin=changes.is_admin, is_active=changes.is_active, password=changes.password
        )

        # Validate password if provided
        if changes.password is not None:
            if strict_password_checking:
                is_valid, error_msg = validate_password_strength(changes.password)
                if not is_valid:
                    raise ValueError(error_msg)
            elif not changes.password:
                raise ValueError("Password cannot be empty")

        if (changes.display_name, changes.password, changes.is_admin, changes.is_active) == (None, None, None, None):
            return user

        # Rotating the password revokes every token issued under the old one (the query raises the token
        # epoch). A JWT is self-contained, so without that a stolen token survives the password change meant
        # to evict the thief - and sliding-window refresh renews it indefinitely.
        password_hash = hash_password(changes.password) if changes.password is not None else None

        def apply_changes(q: Queries) -> UserDTO | None:
            if changes.is_admin is not None or changes.is_active is not None:
                q.locks.acquire(DatabaseLock.ADMIN_ACCOUNTS)
                self._assert_not_last_admin(q, user_id, is_admin=changes.is_admin, is_active=changes.is_active)
            q.users.update(
                user_id,
                display_name=changes.display_name,
                password_hash=password_hash,
                is_admin=changes.is_admin,
                is_active=changes.is_active,
            )
            return q.users.get(user_id)

        updated_user = self._queries.run(apply_changes)
        if updated_user is None:
            raise RuntimeError("Failed to retrieve updated user")
        return updated_user

    def delete(self, user_id: str) -> None:
        """Delete user."""
        user = self.get(user_id)
        if user is None:
            raise ValueError(f"User {user_id} not found")

        self._assert_system_user_protected(user_id, is_deleting=True)

        def delete_user(q: Queries) -> None:
            q.locks.acquire(DatabaseLock.ADMIN_ACCOUNTS)
            self._assert_not_last_admin(q, user_id, is_deleting=True)
            # Read first: the account's projects cascade with it, and every member's workspace in them.
            workspaces = q.projects.workspaces_in_owned(user_id)
            q.users.delete(user_id)
            # The account's projects cascade with it; its boards stay, for admins, in no project.
            q.boards.release_owned(user_id)
            # Projects, workspaces and client state cascade with the account; the media references they held
            # would otherwise protect a departed account's intermediates from every cleanup forever.
            # Workflows and quarantined projects do not cascade, so their references stay with them.
            q.media_references.delete_owned_by(user_id, "project", "project_workspace", "client_state")
            for member, project_id in workspaces:
                q.media_references.delete(owner_kind="project_workspace", user_id=member, owner_id=project_id)

        self._queries.run(delete_user)

    def authenticate(self, email: str, password: str) -> UserDTO | None:
        """Authenticate user credentials."""
        credentials = self._queries.users.get_credentials(email)
        if credentials is None:
            return None
        user, password_hash = credentials

        # The system account is not a login account. It owns everything migrated from
        # before multiuser support, so a token bearing `user_id="system"` reads and writes
        # all of it — and `_assert_system_user_protected` only stops a password being set
        # from *now on*. An instance that set one through the old hole still carries a
        # usable hash, and the migration that clears it cannot reach a row damaged by
        # direct SQL afterwards. Refusing here makes "system cannot authenticate" hold
        # regardless of what the row contains.
        if user.user_id == SYSTEM_USER_ID:
            return None

        if not verify_password(password, password_hash):
            return None

        last_login_at = datetime.now(timezone.utc)
        self._queries.users.record_login(user.user_id, last_login_at)

        # Report the login just recorded rather than the one the row was read with.
        return user.model_copy(update={"last_login_at": last_login_at})

    def has_admin(self) -> bool:
        """Check if any admin user exists."""
        return self._queries.users.count_active_admins() > 0

    def create_admin(self, user_data: UserCreateRequest, strict_password_checking: bool = True) -> UserDTO:
        """Create the first admin user (for initial setup).

        The "no admin exists yet" condition is enforced inside the INSERT's own transaction rather
        than by a preceding has_admin() call. `POST /auth/setup` is necessarily unauthenticated
        during the first-run window and runs in the threadpool, so two concurrent requests can both
        pass a check made in a separate transaction and both create an administrator. Callers may
        still check has_admin() first for a friendly error; this is the backstop that decides.
        """
        # Force is_admin to True
        admin_data = UserCreateRequest(
            email=user_data.email,
            display_name=user_data.display_name,
            password=user_data.password,
            is_admin=True,
        )
        return self._create(admin_data, strict_password_checking=strict_password_checking, require_no_admin=True)

    def list_users(self, limit: int = 100, offset: int = 0) -> list[UserDTO]:
        """List all users."""
        return self._queries.users.page(limit, offset)

    def get_admin_email(self) -> str | None:
        """Get the email address of the first active admin user."""
        return self._queries.users.first_active_admin_email()

    def has_single_user_work(self) -> bool:
        """Whether work made in single-user mode exists that no signed-in account sees."""
        return self._queries.users.has_movable_work(SYSTEM_USER_ID)

    def single_user_work(self, admin_id: str) -> SingleUserWork:
        """What `transfer_single_user_work` would move to this administrator."""
        return self._queries.users.movable_work(SYSTEM_USER_ID, admin_id)

    def transfer_single_user_work(
        self, admin_id: str, with_client_state: bool = False
    ) -> tuple[SingleUserWorkTransfer, ClientStateTransfer]:
        """Move the work of single-user mode to this administrator; what moved, and what a conflict left behind."""

        def transfer(q: Queries) -> tuple[SingleUserWorkTransfer, ClientStateTransfer]:
            # Every transfer and every change of who administers the instance takes this lock: two administrators
            # transferring at once cannot split the work, and the recipient is still an administrator when it lands.
            # Admission holds off an enqueue (on MySQL), whose item would otherwise stay behind with the old owner.
            q.locks.acquire(DatabaseLock.ADMIN_ACCOUNTS, DatabaseLock.SESSION_QUEUE_ADMISSION)
            admin = q.users.get(admin_id)
            if admin is None or admin.user_id == SYSTEM_USER_ID or not (admin.is_admin and admin.is_active):
                raise PermissionError("Only an active administrator can receive the work of single-user mode")
            # A running job reads and saves as `system`: once its media moved, it would fail.
            if q.users.queue_started(SYSTEM_USER_ID):
                raise ValueError(
                    "A job from single-user mode is still running, so nothing was moved. Try again when it finishes. "
                    "If the server is stopped, start it once: it clears jobs a crash interrupted."
                )
            client_state = (
                q.users.transfer_client_state(SYSTEM_USER_ID, admin_id)
                if with_client_state
                else ClientStateTransfer(0, 0)
            )
            return q.users.transfer_work(SYSTEM_USER_ID, admin_id), client_state

        _logger.info(f"Transferring the work of single-user mode to administrator {admin_id}")
        try:
            moved, client_state = self._queries.run(transfer)
        except UniqueViolation as e:
            # The administrator created a row under a key the transfer was moving (a wildcard name, say) meanwhile.
            raise ValueError("Your work changed during the transfer; nothing was moved. Try again.") from e
        _log_transfer(moved, SYSTEM_USER_ID, admin_id, client_state.moved, client_state.skipped)
        return moved, client_state

    def return_work_to_single_user(self, user_id: str) -> tuple[SingleUserWorkTransfer, ClientStateTransfer]:
        """Move an account's work to the internal `system` account, so that single-user mode lists it again."""

        def transfer(q: Queries) -> tuple[SingleUserWorkTransfer, ClientStateTransfer]:
            # The same locks as a transfer to an administrator: the two cannot interleave, and no job of the
            # account's is enqueued meanwhile (MySQL writers read committed rows, so `queue_started` cannot see it).
            q.locks.acquire(DatabaseLock.ADMIN_ACCOUNTS, DatabaseLock.SESSION_QUEUE_ADMISSION)
            if user_id == SYSTEM_USER_ID or q.users.get(user_id) is None:
                raise ValueError("No such account")
            # A running job reads and saves as its owner, and a queued one would run as `system`, which may not read
            # what the account could (a board another account shared with it): either would fail.
            if q.users.queue_started(user_id, pending_counts=True):
                raise ValueError(
                    "This account has queued jobs, so nothing was moved. Let them finish or cancel them first."
                )
            return q.users.transfer_work(user_id, SYSTEM_USER_ID), q.users.transfer_client_state(
                user_id, SYSTEM_USER_ID
            )

        _logger.info(f"Returning the work of account {user_id} to single-user mode")
        try:
            moved, client_state = self._queries.run(transfer)
        except UniqueViolation as e:
            raise ValueError("The account's work changed during the transfer; nothing was moved. Try again.") from e
        _log_transfer(moved, user_id, SYSTEM_USER_ID, client_state.moved, client_state.skipped)
        return moved, client_state

    def count_admins(self) -> int:
        """Count active admin users."""
        return self._queries.users.count_active_admins()

    def _assert_not_last_admin(
        self,
        q: Queries,
        user_id: str,
        *,
        is_deleting: bool = False,
        is_admin: bool | None = None,
        is_active: bool | None = None,
    ) -> None:
        """Reject a change that would drop the number of active administrators to zero.

        Called in the transaction that performs the write, which holds the `ADMIN_ACCOUNTS` lock: every change
        to who is an active administrator takes it first. Reading the count in a separate transaction is what
        made this a TOCTOU: two callers could each observe two admins and each proceed to remove one. On SQLite
        the transaction alone serializes them; on a server the lock does.

        ``is_admin``/``is_active`` are the *requested* values, where ``None`` means "not being
        changed" — deletion is signalled separately by ``is_deleting`` rather than by both
        being ``None``, which would also describe a rename. Only a change that actually
        revokes administrator status is checked, so renaming the last admin stays allowed.
        """
        user = q.users.get(user_id)
        if user is None:
            return

        # An admin who is already inactive is not counted, so removing them changes nothing.
        if not (user.is_admin and user.is_active):
            return

        if not (is_deleting or is_admin is False or is_active is False):
            return

        if q.users.count_active_admins() <= 1:
            raise LastAdministratorError(LAST_ADMIN_DETAIL)

    def _assert_system_user_protected(
        self,
        user_id: str,
        *,
        is_deleting: bool = False,
        is_admin: bool | None = None,
        is_active: bool | None = None,
        password: str | None = None,
    ) -> None:
        """Reject changes to the ``system`` account that no legitimate operation needs.

        The system row owns every board, image, workflow, and queue item carried over from
        before multiuser support. Deleting or deactivating it strands all of that: queued
        items are rejected at dequeue and media reads and saves raise ``PermissionError``.

        Promotion and password-setting are refused for a different reason. The system row
        is active but has an empty password hash, so it can never authenticate — yet
        ``count_admins()`` and ``has_admin()`` count any active admin row. Promoting it
        therefore inflates the administrator count with an administrator nobody can log in
        as, which is enough to satisfy the last-admin guard while the real administrator is
        demoted, leaving the instance with no usable administration and no way back in.
        Keeping the system row permanently non-admin is what makes that count mean
        "administrators who can actually log in". Giving it a password would turn the owner
        of all pre-multiuser content into a login account, which is the same hole from the
        other end.

        Lives in the service rather than only in the routes so the ``invoke-usermod`` /
        ``invoke-userdel`` CLIs, which construct :class:`UserService` directly, are covered
        too — the same reasoning that moved the last-admin invariant down here.
        """
        if user_id != SYSTEM_USER_ID:
            return
        if is_deleting or is_active is False or is_admin is True or password is not None:
            raise SystemUserProtectedError(SYSTEM_USER_PROTECTED_DETAIL)


def _log_transfer(
    transfer: SingleUserWorkTransfer, from_user: str, to_user: str, client_state: int = 0, client_state_skipped: int = 0
) -> None:
    moved = ", ".join(f"{kind}={count}" for kind, count in transfer.moved.model_dump().items() if count)
    if client_state:
        moved = ", ".join(filter(None, (moved, f"client_state={client_state}")))
    skipped = ", ".join(f"{kind}={count}" for kind, count in transfer.skipped.model_dump().items() if count)
    if client_state_skipped:
        skipped = ", ".join(filter(None, (skipped, f"client_state={client_state_skipped}")))
    _logger.info(f"Transferred work from {from_user} to {to_user}: {moved or 'nothing'}")
    if skipped:
        _logger.info(f"Left work with {from_user}, {to_user} holding the same keys: {skipped}")
