"""Default implementation of the user service."""

import functools
from collections.abc import Sequence
from datetime import datetime, timezone
from uuid import uuid4

from pydantic_core import PydanticCustomError

from invokeai.app.services.auth.password_utils import hash_password, validate_password_strength, verify_password
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import UniqueViolation
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.shared.database.queries.locks import DatabaseLock
from invokeai.app.services.shared.database.queries.users import UNCHANGED, Unchanged
from invokeai.app.services.users.users_base import UserServiceBase
from invokeai.app.services.users.users_common import (
    ACCOUNT_EXISTS_DETAIL,
    LAST_ADMIN_DETAIL,
    NEEDS_IDENTIFIER_DETAIL,
    SYSTEM_USER_ID,
    SYSTEM_USER_PROTECTED_DETAIL,
    ClientStateTransfer,
    CredentialsChangedError,
    ExternalAuthorize,
    ExternalIdentity,
    ExternalLinkRefused,
    ExternalSignInCode,
    ExternalSignInRefused,
    IdentityAlreadyLinkedError,
    IdentityNotFoundError,
    LastAdministratorError,
    SingleUserWork,
    SingleUserWorkTransfer,
    SystemUserProtectedError,
    UserCreateRequest,
    UserDTO,
    UserIdentityDTO,
    UserNotFoundError,
    UserUpdateRequest,
    fold_email,
    normalize_username,
    validate_email_with_special_domains,
)
from invokeai.backend.util.logging import InvokeAILogger

_logger = InvokeAILogger.get_logger()

# The longest provider or subject a `user_identities` row holds (`Key()`).
_MAX_IDENTITY_FIELD_LENGTH = 255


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
        link: ExternalIdentity | None = None,
    ) -> UserDTO:
        """Insert a user, optionally conditional on no administrator existing yet.

        `require_no_admin` is checked in the transaction that inserts, so that the check and the write are one
        atomic step - see `create_admin` for why that matters.
        """
        # Validate password strength; an account without a password signs in through an external provider only
        if user_data.password is None:
            pass
        elif strict_password_checking:
            is_valid, error_msg = validate_password_strength(user_data.password)
            if not is_valid:
                raise ValueError(error_msg)
        elif not user_data.password:
            raise ValueError("Password cannot be empty")
        if link is not None and link.by_email:
            raise ValueError("An identity that names its account by email has nothing to link")

        if user_data.email is None and user_data.username is None:
            raise ValueError(NEEDS_IDENTIFIER_DETAIL)
        if user_data.email is not None and self._queries.users.get_by_email(user_data.email) is not None:
            raise ValueError(f"User with email {user_data.email} already exists")
        if user_data.username is not None and self._queries.users.get_by_username(user_data.username) is not None:
            raise ValueError(f"User with username {user_data.username} already exists")

        user_id = str(uuid4())
        # Hash before opening the transaction: hashing is deliberately slow, and on SQLite a transaction holds
        # the database's process-wide lock.
        password_hash = hash_password(user_data.password) if user_data.password is not None else ""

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
                    username=user_data.username,
                    password_hash=password_hash,
                    is_admin=user_data.is_admin,
                )
            except UniqueViolation as e:
                raise ValueError(ACCOUNT_EXISTS_DETAIL) from e
            if link is not None:
                try:
                    self._link_in_transaction(q, user_id, link)
                except UniqueViolation as e:
                    raise IdentityAlreadyLinkedError() from e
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
        """Get user by email; the email is normalized as a stored one is."""
        try:
            email = validate_email_with_special_domains(email.strip())
        except ValueError:
            return None
        return self._queries.users.get_by_email(email)

    def get_by_username(self, username: str) -> UserDTO | None:
        """Get user by username, ignoring case; the username is normalized as a stored one is."""
        try:
            username = normalize_username(username)
        except ValueError:
            return None
        return self._queries.users.get_by_username(username)

    def update(
        self,
        user_id: str,
        changes: UserUpdateRequest,
        strict_password_checking: bool = True,
        expected_token_epoch: int | None = None,
    ) -> UserDTO:
        """Update user."""
        # Check if user exists
        user = self.get(user_id)
        if user is None:
            raise ValueError(f"User {user_id} not found")
        if expected_token_epoch is not None and user.token_epoch != expected_token_epoch:
            raise CredentialsChangedError()

        self._assert_system_user_protected(
            user_id,
            is_admin=changes.is_admin,
            is_active=changes.is_active,
            password=changes.password,
            changes_identifier=bool(changes.username or changes.email or changes.clear_username or changes.clear_email),
        )

        # Validate password if provided
        if changes.password is not None:
            if strict_password_checking:
                is_valid, error_msg = validate_password_strength(changes.password)
                if not is_valid:
                    raise ValueError(error_msg)
            elif not changes.password:
                raise ValueError("Password cannot be empty")

        # An email the account has already is no change: it must not revoke the account's tokens.
        email_change = _change(changes.email, changes.clear_email)
        if email_change == user.email:
            email_change = UNCHANGED
        sets_username = changes.username is not None or changes.clear_username
        sets_email = email_change is not UNCHANGED
        if (changes.password, changes.is_admin, changes.is_active) == (None, None, None) and not (
            sets_username or sets_email
        ):
            return user

        # Rotating the password or changing the email revokes every token issued before (the query raises the token
        # epoch). A JWT is self-contained, so without that a stolen token survives the password change meant
        # to evict the thief - and sliding-window refresh renews it indefinitely.
        password_hash = hash_password(changes.password) if changes.password is not None else None

        def apply_changes(q: Queries) -> UserDTO | None:
            if changes.is_admin is not None or changes.is_active is not None:
                q.locks.acquire(DatabaseLock.ADMIN_ACCOUNTS)
                self._assert_not_last_admin(q, user_id, is_admin=changes.is_admin, is_active=changes.is_active)
            if expected_token_epoch is not None or sets_username or sets_email:
                # Decided from the locked row: a password reset either committed before this or waits for us, and two
                # requests that each clear one of the account's two identifiers cannot both pass.
                q.users.lock(user_id)
                current = q.users.get(user_id)
                if current is None:
                    raise ValueError(f"User {user_id} not found")
                if expected_token_epoch is not None and current.token_epoch != expected_token_epoch:
                    raise CredentialsChangedError()
                if sets_username or sets_email:
                    self._assert_identifiers(q, current, changes)
            try:
                q.users.update(
                    user_id,
                    username=_change(changes.username, changes.clear_username),
                    email=email_change,
                    password_hash=password_hash,
                    is_admin=changes.is_admin,
                    is_active=changes.is_active,
                )
            except UniqueViolation as e:
                raise ValueError(ACCOUNT_EXISTS_DETAIL) from e
            return q.users.get(user_id)

        updated_user = self._queries.run(apply_changes)
        if updated_user is None:
            raise RuntimeError("Failed to retrieve updated user")
        return updated_user

    @staticmethod
    def _assert_identifiers(q: Queries, current: UserDTO, changes: UserUpdateRequest) -> None:
        """Reject a change that leaves the account without a username and an email, or takes one another account has."""
        user_id = current.user_id
        username = None if changes.clear_username else changes.username or current.username
        email = None if changes.clear_email else changes.email or current.email
        if username is None and email is None:
            raise ValueError(NEEDS_IDENTIFIER_DETAIL)
        if changes.username is not None:
            holder = q.users.get_by_username(changes.username)
            if holder is not None and holder.user_id != user_id:
                raise ValueError(f"User with username {username} already exists")
        if changes.email is not None:
            holder = q.users.get_by_email(email)
            if holder is not None and holder.user_id != user_id:
                raise ValueError(f"User with email {email} already exists")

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

    def record_login(self, user: UserDTO) -> UserDTO:
        """Record a sign-in of the account now."""
        at = datetime.now(timezone.utc)
        self._queries.users.record_login(user.user_id, at)
        # The account as the caller verified it, never read again: a password reset since then has raised the token
        # epoch, and a session for these credentials must carry the old one.
        return user.model_copy(update={"last_login_at": at})

    def verify_password(self, user_id: str, password: str) -> bool:
        """Whether this is the account's password. Looks the account up by id and records no login."""
        password_hash = self._queries.users.get_password_hash(user_id)
        if password_hash is None or user_id == SYSTEM_USER_ID:
            return False
        return verify_password(password, password_hash)

    def verify_credentials(self, identifier: str, password: str) -> UserDTO | None:
        """The account these credentials sign in to, by username or email, without recording a login. An identifier
        with an `@` is an email, any other a username.

        Every way to fail runs one bcrypt verification (an unknown or invalid identifier, the system account and an
        account without a password against a dummy hash), so that what a failure costs does not say which accounts
        exist.
        """
        credentials = self._credentials(identifier.strip())
        if credentials is None:
            _verify_against_dummy(password)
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
            _verify_against_dummy(password)
            return None

        # An account made at an external sign-in has no password to match.
        if not password_hash:
            _verify_against_dummy(password)
            return None
        if not verify_password(password, password_hash):
            return None

        return user

    def _credentials(self, identifier: str) -> tuple[UserDTO, str] | None:
        if "@" in identifier:
            try:
                email = validate_email_with_special_domains(identifier)
            except ValueError:
                return None
            return self._queries.users.get_credentials(email)
        try:
            username = normalize_username(identifier)
        except ValueError:
            return None
        return self._queries.users.get_credentials_by_username(username)

    def has_admin(self) -> bool:
        """Check if any admin user exists."""
        return self._queries.users.count_active_admins() > 0

    def create_admin(
        self,
        user_data: UserCreateRequest,
        strict_password_checking: bool = True,
        link: ExternalIdentity | None = None,
    ) -> UserDTO:
        """Create the first admin user (for initial setup).

        The "no admin exists yet" condition is enforced inside the INSERT's own transaction rather
        than by a preceding has_admin() call. `POST /auth/setup` is necessarily unauthenticated
        during the first-run window and runs in the threadpool, so two concurrent requests can both
        pass a check made in a separate transaction and both create an administrator. Callers may
        still check has_admin() first for a friendly error; this is the backstop that decides.
        """
        if user_data.password is None:
            raise ValueError("Password cannot be empty")
        # Force is_admin to True
        admin_data = UserCreateRequest(
            email=user_data.email,
            username=user_data.username,
            password=user_data.password,
            is_admin=True,
        )
        return self._create(
            admin_data, strict_password_checking=strict_password_checking, require_no_admin=True, link=link
        )

    def list_users(self, limit: int = 100, offset: int = 0) -> list[UserDTO]:
        """List all users."""
        return self._queries.users.page(limit, offset)

    def get_first_admin(self) -> UserDTO | None:
        """The first active administrator, by creation; None if there is none."""
        return self._queries.users.first_active_admin()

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

    def sign_in_external(
        self, identity: ExternalIdentity, *, auto_create: bool, authorize: ExternalAuthorize | None = None
    ) -> UserDTO:
        """Resolve an external identity to the account it signs in to, and record the login."""
        try:
            return self._sign_in_external(identity, auto_create, authorize)
        except UniqueViolation:
            # A concurrent first sign-in inserted a row after we read that none existed. Of the same person, the
            # account or the identity is there now and resolves. Of another person who took the name first, the
            # second run finds the name taken: the account is made without it (or, with no email either, refused).
            pass
        except ExternalSignInRefused as e:
            # A first sign-in of the same person that committed between our reads: the account it made looked like
            # somebody else's (its email, or its username).
            looked_taken = e.code in ("email_conflict", "username_conflict", "no_identifier")
            if (
                identity.by_email
                or not looked_taken
                or self.identity_owner(identity.provider, identity.subject) is None
            ):
                raise
        return self._sign_in_external(identity, auto_create, authorize)

    def _sign_in_external(
        self, identity: ExternalIdentity, auto_create: bool, authorize: ExternalAuthorize | None
    ) -> UserDTO:
        def refused(code: ExternalSignInCode) -> ExternalSignInRefused:
            return ExternalSignInRefused(code, identity)

        def create(email: str | None, username: str | None, link: bool) -> UserDTO:
            if authorize is not None:
                authorize(None, email)
            return self._create_external_account(identity, email, username, link=link)

        if identity.by_email:
            if identity.email is None:
                raise refused("email_missing")
            candidates = self._candidates(identity.subject)
            exact = [candidate for candidate in candidates if candidate.email == identity.subject]
            if exact or len(candidates) == 1:
                return self._complete_sign_in(identity, exact[0] if exact else candidates[0], None, authorize)
            if candidates:
                raise refused("email_conflict")
            if not auto_create:
                raise refused("no_account")
            return create(identity.subject, self._new_username(identity), False)

        linked = self._queries.user_identities.get_by_subject(identity.provider, identity.subject)
        if linked is not None:
            user = self._queries.users.get(linked.user_id)
            # The link again, after the account: an unlink removes the link and raises the token epoch together, so an
            # account read after it must not be paired with the link read before it.
            if user is None or self.identity_owner(identity.provider, identity.subject) != user.user_id:
                raise refused("not_linked")
            return self._complete_sign_in(identity, user, linked.identity_id, authorize)
        if not auto_create:
            raise refused("not_linked")
        username = self._new_username(identity)
        if identity.email is not None:
            if not identity.email_verified:
                raise refused("email_unverified")
            if self._candidates(identity.email):
                raise refused("email_conflict")
        if self._names_a_password_account(identity):
            raise refused("username_conflict")
        # A name alone names the account: without a usable one there is nothing to sign in to it by.
        if identity.email is None and username is None:
            raise refused("no_identifier")
        return create(identity.email, username, True)

    def _new_username(self, identity: ExternalIdentity) -> str | None:
        """The provider's name as the new account's username, if it is a valid one that no account has (ignoring
        case); None otherwise. The name is used only to create an account: a later sign-in never renames one."""
        if identity.name is None:
            return None
        try:
            username = normalize_username(identity.name)
        except ValueError:
            return None
        return None if self._queries.users.get_by_username(username) is not None else username

    def _names_a_password_account(self, identity: ExternalIdentity) -> bool:
        """Whether the provider's id, name or login name is the username of an account that has a password and no
        identity of this provider: most likely the person's own from before the provider, which a new account would
        leave behind. Accounts the provider already signs in to are other people who happen to share the name."""
        for name in (identity.subject, identity.name, identity.login_name):
            holder = None if name is None else self.get_by_username(name)
            if (
                holder is not None
                and holder.has_password
                and holder.user_id != SYSTEM_USER_ID
                and all(linked.provider != identity.provider for linked in self.list_identities(holder.user_id))
            ):
                return True
        return False

    def _candidates(self, email: str) -> list[UserDTO]:
        """The accounts whose email equals this one ignoring ASCII case, on every backend."""
        folded = fold_email(email)
        return [
            user
            for user in self._queries.users.find_by_email_ignoring_case(email)
            if user.email is not None and fold_email(user.email) == folded
        ]

    def _complete_sign_in(
        self, identity: ExternalIdentity, user: UserDTO, identity_id: str | None, authorize: ExternalAuthorize | None
    ) -> UserDTO:
        if user.user_id == SYSTEM_USER_ID or not user.is_active:
            raise ExternalSignInRefused("inactive", identity)
        if authorize is not None:
            authorize(user.user_id, user.email)
        at = datetime.now(timezone.utc)

        def record(q: Queries) -> None:
            q.users.record_login(user.user_id, at)
            if identity_id is not None:
                q.user_identities.record_login(identity_id, at, identity.email)

        self._queries.run(record)
        return user.model_copy(update={"last_login_at": at})

    def _create_external_account(
        self, identity: ExternalIdentity, email: str | None, username: str | None, link: bool = False
    ) -> UserDTO:
        """An account without a password, never an administrator, and its identity if `link`, in one transaction."""
        user_id = str(uuid4())
        at = datetime.now(timezone.utc)

        def create(q: Queries) -> UserDTO | None:
            q.users.insert(user_id=user_id, email=email, username=username, password_hash="", is_admin=False)
            q.users.record_login(user_id, at)
            if link:
                self._link_in_transaction(q, user_id, identity, at)
            return q.users.get(user_id)

        user = self._queries.run(create)
        if user is None:
            raise RuntimeError("Failed to retrieve created user")
        return user

    def link_external(
        self, identity: ExternalIdentity, identifier: str, password: str, *, authorize: ExternalAuthorize | None = None
    ) -> UserDTO:
        """Link an external identity to the account whose credentials these are (username or email, and password)."""
        if identity.by_email:
            raise ExternalLinkRefused("not_linkable")
        user = self.verify_credentials(identifier, password)
        if user is None:
            raise ExternalLinkRefused("invalid_credentials")
        if not user.is_active:
            raise ExternalLinkRefused("inactive")
        if authorize is not None:
            authorize(user.user_id, user.email)
        at = datetime.now(timezone.utc)

        def link(q: Queries) -> None:
            # The password check takes long enough for a reset or a deactivation to commit meanwhile; under the row's
            # lock none can until the link is written.
            q.users.lock(user.user_id)
            current = q.users.get(user.user_id)
            if current is None or current.token_epoch != user.token_epoch:
                raise ExternalLinkRefused("invalid_credentials")
            if not current.is_active:
                raise ExternalLinkRefused("inactive")
            owner = q.user_identities.owner(identity.provider, identity.subject)
            if owner is None:
                self._link_in_transaction(q, user.user_id, identity, at)
            elif owner == user.user_id:
                existing = q.user_identities.get_by_subject(identity.provider, identity.subject)
                if existing is not None:
                    q.user_identities.record_login(existing.identity_id, at, identity.email)
            else:
                raise ExternalLinkRefused("already_linked")
            q.users.record_login(user.user_id, at)

        try:
            self._queries.run(link)
        except UniqueViolation:
            # The same identity was linked concurrently; run again, which finds who owns it.
            self._queries.run(link)
        return user.model_copy(update={"last_login_at": at})

    @staticmethod
    def _link_in_transaction(q: Queries, user_id: str, identity: ExternalIdentity, at: datetime | None = None) -> None:
        """Insert the identity of an account, recording `at` as its login if given. Raises `UniqueViolation` when it is taken."""
        identity_id = str(uuid4())
        q.user_identities.insert(
            identity_id=identity_id,
            user_id=user_id,
            provider=identity.provider,
            subject=identity.subject,
            email=identity.email,
        )
        if at is not None:
            q.user_identities.record_login(identity_id, at, None)

    def identity_owner(self, provider: str, subject: str) -> str | None:
        """The account an external identity is linked to."""
        return self._queries.user_identities.owner(provider, subject)

    def list_identities(self, user_id: str) -> list[UserIdentityDTO]:
        """The account's external identities, oldest first."""
        return self._queries.user_identities.list_for_user(user_id)

    def link_identity(self, user_id: str, provider: str, subject: str, email: str | None = None) -> UserIdentityDTO:
        """Link an external identity to an account."""
        if self.get(user_id) is None:
            raise UserNotFoundError(f"User {user_id} not found")
        self._assert_system_user_protected(user_id, is_linking=True)
        for name, value in (("provider", provider), ("subject", subject)):
            if not value.strip() or len(value) > _MAX_IDENTITY_FIELD_LENGTH:
                raise ValueError(f"The identity's {name} must have 1 to {_MAX_IDENTITY_FIELD_LENGTH} characters")
        if email is not None:
            try:
                email = validate_email_with_special_domains(email)
            except PydanticCustomError as e:
                raise ValueError(str(e)) from e

        def link(q: Queries) -> UserIdentityDTO | None:
            owner = q.user_identities.owner(provider, subject)
            if owner is not None:
                raise IdentityAlreadyLinkedError(owner)
            q.user_identities.insert(
                identity_id=str(uuid4()), user_id=user_id, provider=provider, subject=subject, email=email
            )
            return q.user_identities.get_by_subject(provider, subject)

        try:
            linked = self._queries.run(link)
        except UniqueViolation as e:
            raise IdentityAlreadyLinkedError(self.identity_owner(provider, subject)) from e
        if linked is None:
            raise RuntimeError("Failed to retrieve linked identity")
        return linked

    def unlink_identity(self, user_id: str, identity_id: str) -> None:
        """Remove one of the account's external identities, and revoke its tokens."""

        def unlink(q: Queries) -> None:
            # The account's row first, then its identities, the order a sign-in and a link lock them in.
            q.users.lock(user_id)
            if not q.user_identities.delete(identity_id, user_id):
                raise IdentityNotFoundError(f"User {user_id} has no identity {identity_id}")
            q.users.raise_token_epoch(user_id)

        self._queries.run(unlink)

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
        changes_identifier: bool = False,
        is_linking: bool = False,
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
        other end. An email or an external identity would make it reachable the same way.

        Lives in the service rather than only in the routes so the ``invoke-usermod`` /
        ``invoke-userdel`` CLIs, which construct :class:`UserService` directly, are covered
        too — the same reasoning that moved the last-admin invariant down here.
        """
        if user_id != SYSTEM_USER_ID:
            return
        if (
            is_deleting
            or is_active is False
            or is_admin is True
            or password is not None
            or changes_identifier
            or is_linking
        ):
            raise SystemUserProtectedError(SYSTEM_USER_PROTECTED_DETAIL)


@functools.cache
def _dummy_hash() -> str:
    # Made on first use, with the cost every real hash has.
    return hash_password("dummy")


def _verify_against_dummy(password: str) -> None:
    verify_password(password, _dummy_hash())


def _change(value: str | None, clear: bool) -> str | None | Unchanged:
    """The value for `UserQueries.update`: cleared, set, or left."""
    return None if clear else UNCHANGED if value is None else value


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
