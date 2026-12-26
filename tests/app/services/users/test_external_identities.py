"""External identities: sign-in resolution, linking, and the administrator's tools."""

from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import func, insert, select, update

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.queries.user_identities import UserIdentityQueries
from invokeai.app.services.shared.database.queries.users import UserQueries
from invokeai.app.services.shared.database.schema.users import user_identities
from invokeai.app.services.shared.database.schema.users import users as users_table
from invokeai.app.services.users import users_default
from invokeai.app.services.users.users_common import (
    PROXY_PROVIDER,
    SYSTEM_USER_ID,
    ExternalIdentity,
    ExternalLinkRefused,
    ExternalSignInRefused,
    IdentityAlreadyLinkedError,
    IdentityNotFoundError,
    SystemUserProtectedError,
    UserCreateRequest,
    UserDTO,
    UserNotFoundError,
    UserUpdateRequest,
)
from invokeai.app.services.users.users_default import UserService

PASSWORD = "TestPassword123"


@pytest.fixture
def service(database: Database) -> UserService:
    return UserService(database)


def _account(service: UserService, email: str = "alice@example.com", **kwargs: Any) -> UserDTO:
    return service.create(UserCreateRequest(email=email, password=PASSWORD, **kwargs))


def _by_email(email: str) -> ExternalIdentity:
    return ExternalIdentity(provider=PROXY_PROVIDER, subject=email, email=email, email_verified=True, by_email=True)


def _by_id(
    subject: str = "u-1", email: str | None = "alice@example.com", verified: bool = True, name: str | None = "Alice"
) -> ExternalIdentity:
    return ExternalIdentity(provider=PROXY_PROVIDER, subject=subject, email=email, email_verified=verified, name=name)


def _refusal(service: UserService, identity: ExternalIdentity, auto_create: bool = True) -> ExternalSignInRefused:
    with pytest.raises(ExternalSignInRefused) as refused:
        service.sign_in_external(identity, auto_create=auto_create)
    return refused.value


def _count(database: Database, table: Any) -> int:
    with database.begin(write=False) as conn:
        return conn.execute(select(func.count()).select_from(table)).scalar_one()


def _set_inactive(database: Database, user_id: str) -> None:
    with database.begin(write=True) as conn:
        conn.execute(update(users_table).where(users_table.c.user_id == user_id).values(is_active=False))


# --- Email mode -----------------------------------------------------------------------------------------------------


def test_email_mode_signs_in_to_the_account_with_that_email(service: UserService) -> None:
    alice = _account(service)

    signed_in = service.sign_in_external(_by_email("alice@example.com"), auto_create=False)

    assert signed_in.user_id == alice.user_id
    assert signed_in.last_login_at is not None
    assert service.get(alice.user_id).last_login_at is not None  # type: ignore[union-attr]
    assert service.list_identities(alice.user_id) == []


def test_email_mode_ignores_ascii_case_when_one_account_matches(service: UserService) -> None:
    alice = _account(service, "Alice@example.com")

    assert service.sign_in_external(_by_email("alice@example.com"), auto_create=False).user_id == alice.user_id


def test_email_mode_prefers_the_exact_match_among_accounts_differing_in_case(service: UserService) -> None:
    _account(service, "Alice@example.com")
    exact = _account(service, "alice@example.com")

    assert service.sign_in_external(_by_email("alice@example.com"), auto_create=False).user_id == exact.user_id


def test_email_mode_refuses_accounts_differing_in_case_without_an_exact_match(service: UserService) -> None:
    _account(service, "Alice@example.com")
    _account(service, "ALICE@example.com")

    refused = _refusal(service, _by_email("alice@example.com"))

    assert refused.code == "email_conflict"
    assert refused.can_link is False


def test_email_mode_creates_a_passwordless_non_admin_account(service: UserService) -> None:
    identity = _by_email("new@example.com").model_copy(update={"name": "New Person"})

    created = service.sign_in_external(identity, auto_create=True)

    assert (created.email, created.username) == ("new@example.com", "New Person")
    assert (created.is_admin, created.is_active, created.has_password) == (False, True, False)
    assert created.last_login_at is not None
    assert service.get_by_email("new@example.com") == service.get(created.user_id)
    # Signing in again finds it
    assert service.sign_in_external(identity, auto_create=True).user_id == created.user_id


def test_email_mode_without_auto_create_refuses_an_unknown_email(service: UserService, database: Database) -> None:
    refused = _refusal(service, _by_email("new@example.com"), auto_create=False)

    assert refused.code == "no_account"
    assert refused.can_link is False
    assert service.get_by_email("new@example.com") is None


# --- ID mode --------------------------------------------------------------------------------------------------------


def test_id_mode_creates_the_account_and_its_identity_together(service: UserService) -> None:
    created = service.sign_in_external(_by_id(), auto_create=True)

    assert (created.email, created.username) == ("alice@example.com", "Alice")
    assert (created.is_admin, created.has_password) == (False, False)
    [linked] = service.list_identities(created.user_id)
    assert (linked.provider, linked.subject, linked.email) == (PROXY_PROVIDER, "u-1", "alice@example.com")
    assert linked.last_login_at is not None
    assert service.identity_owner(PROXY_PROVIDER, "u-1") == created.user_id


def test_id_mode_signs_in_to_the_linked_account_and_records_the_login(service: UserService) -> None:
    alice = _account(service)
    service.link_identity(alice.user_id, PROXY_PROVIDER, "u-1", "old@example.com")

    # The provider's email changed, and nothing else matters: the account is the linked one
    signed_in = service.sign_in_external(_by_id(email="new@example.com"), auto_create=False)

    assert signed_in.user_id == alice.user_id
    assert signed_in.last_login_at is not None
    assert service.get(alice.user_id).last_login_at is not None  # type: ignore[union-attr]
    [linked] = service.list_identities(alice.user_id)
    assert linked.email == "new@example.com"
    # The recorded instant (stored to the millisecond), as an aware UTC time like the account's own
    assert linked.last_login_at == signed_in.last_login_at.replace(
        microsecond=signed_in.last_login_at.microsecond // 1000 * 1000
    )  # type: ignore[union-attr]
    assert linked.last_login_at.utcoffset() == timedelta(0)  # type: ignore[union-attr]
    assert linked.created_at.utcoffset() == timedelta(0)


def test_id_mode_keeps_the_identity_email_when_the_provider_reports_none(service: UserService) -> None:
    alice = _account(service)
    service.link_identity(alice.user_id, PROXY_PROVIDER, "u-1", "old@example.com")

    service.sign_in_external(_by_id(email=None), auto_create=False)

    assert service.list_identities(alice.user_id)[0].email == "old@example.com"


@pytest.mark.parametrize(
    ("identity", "code"),
    [
        (_by_id(), "not_linked"),
        (_by_id(email=None), "not_linked"),
    ],
)
def test_id_mode_without_auto_create_refuses_an_unlinked_identity(
    service: UserService, identity: ExternalIdentity, code: str
) -> None:
    refused = _refusal(service, identity, auto_create=False)

    assert refused.code == code
    assert refused.can_link is True


@pytest.mark.parametrize(
    ("identity", "code"),
    [
        (_by_id(verified=False), "email_unverified"),
    ],
)
def test_id_mode_refuses_to_create_an_account_without_a_verified_email(
    service: UserService, database: Database, identity: ExternalIdentity, code: str
) -> None:
    refused = _refusal(service, identity)

    assert refused.code == code
    assert refused.can_link is True
    assert _count(database, users_table) == 1  # `system`
    assert _count(database, user_identities) == 0


@pytest.mark.parametrize("existing", ["alice@example.com", "Alice@Example.com"])
def test_id_mode_refuses_an_email_an_account_has_in_any_ascii_case(
    service: UserService, database: Database, existing: str
) -> None:
    _account(service, existing)

    refused = _refusal(service, _by_id())

    assert refused.code == "email_conflict"
    assert refused.can_link is True
    assert _count(database, users_table) == 2
    assert _count(database, user_identities) == 0


# --- Accounts that may not sign in ----------------------------------------------------------------------------------


@pytest.mark.parametrize("by_email", [True, False])
def test_an_inactive_account_is_refused_without_a_way_to_link(
    service: UserService, database: Database, by_email: bool
) -> None:
    alice = _account(service)
    identity = _by_email("alice@example.com")
    if not by_email:
        service.link_identity(alice.user_id, PROXY_PROVIDER, "u-1")
        identity = _by_id()
    _set_inactive(database, alice.user_id)

    refused = _refusal(service, identity)

    assert refused.code == "inactive"
    assert refused.can_link is False
    assert service.get(alice.user_id).last_login_at is None  # type: ignore[union-attr]


def test_the_system_account_cannot_be_signed_in_to(service: UserService) -> None:
    system = service.get(SYSTEM_USER_ID)
    assert system is not None

    assert _refusal(service, _by_email(system.email)).code == "inactive"


def test_the_system_account_cannot_be_linked_even_in_the_table(service: UserService, database: Database) -> None:
    with pytest.raises(SystemUserProtectedError):
        service.link_identity(SYSTEM_USER_ID, PROXY_PROVIDER, "u-1")
    with database.begin(write=True) as conn:
        conn.execute(
            insert(user_identities).values(
                identity_id="i", user_id=SYSTEM_USER_ID, provider=PROXY_PROVIDER, subject="u-1"
            )
        )

    assert _refusal(service, _by_id()).code == "inactive"


def test_a_concurrent_first_sign_in_resolves_to_the_account_the_other_created(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = _by_id()
    real = UserQueries.find_by_email_ignoring_case
    winner: list[UserDTO] = []
    raced: list[bool] = []

    def other_request_wins_first(self: UserQueries, email: str) -> Any:
        found = real(self, email)
        if not raced:
            # Our read found no account; the other request creates it before we insert.
            raced.append(True)
            winner.append(UserService(database).sign_in_external(identity, auto_create=True))
        return found

    monkeypatch.setattr(UserQueries, "find_by_email_ignoring_case", other_request_wins_first)

    signed_in = service.sign_in_external(identity, auto_create=True)

    assert signed_in.user_id == winner[0].user_id
    assert _count(database, users_table) == 2  # `system` and the one account
    assert _count(database, user_identities) == 1


def _lose_the_first_sign_in_race(
    monkeypatch: pytest.MonkeyPatch, database: Database, identity: ExternalIdentity
) -> list[UserDTO]:
    """The first sign-in finds no account; then another request creates it, so that the insert fails."""
    real = UserQueries.find_by_email_ignoring_case
    winner: list[UserDTO] = []
    raced: list[bool] = []

    def other_request_wins_first(self: UserQueries, email: str) -> Any:
        found = real(self, email)
        if not raced:
            raced.append(True)
            winner.append(UserService(database).sign_in_external(identity, auto_create=True))
        return found

    monkeypatch.setattr(UserQueries, "find_by_email_ignoring_case", other_request_wins_first)
    return winner


def test_the_second_run_after_a_lost_race_asks_authorize_about_the_account_it_found(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = _by_id()
    winner = _lose_the_first_sign_in_race(monkeypatch, database, identity)
    asked: list[tuple[str | None, str | None]] = []

    service.sign_in_external(
        identity, auto_create=True, authorize=lambda user_id, email: asked.append((user_id, email))
    )

    assert asked == [(None, "alice@example.com"), (winner[0].user_id, "alice@example.com")]


def test_the_second_run_after_a_lost_race_can_still_be_refused_by_authorize(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = _by_id()
    winner = _lose_the_first_sign_in_race(monkeypatch, database, identity)

    def refuse_an_existing_account(user_id: str | None, email: str | None) -> None:
        if user_id is not None:
            raise PermissionError("refused")

    with pytest.raises(PermissionError):
        service.sign_in_external(identity, auto_create=True, authorize=refuse_an_existing_account)

    # The refusal wrote nothing: the winner's recorded login is the one from its own creation.
    assert service.get(winner[0].user_id).last_login_at == winner[0].last_login_at  # type: ignore[union-attr]


# --- the username of an account the provider's name creates ------------------------------------------------------------


def test_email_mode_signs_in_again_without_changing_the_username(service: UserService) -> None:
    first = service.sign_in_external(
        _by_email("new@example.com").model_copy(update={"name": "New Person"}), auto_create=True
    )
    again = service.sign_in_external(
        _by_email("new@example.com").model_copy(update={"name": "Someone Else"}), auto_create=True
    )

    assert again.user_id == first.user_id
    assert service.get(first.user_id).username == "New Person"  # type: ignore[union-attr]


def test_the_name_is_normalized_before_it_becomes_the_username(service: UserService) -> None:
    created = service.sign_in_external(_by_id(name="  \uff21lice   Liddell "), auto_create=True)

    assert created.username == "Alice Liddell"
    assert service.get_by_username("alice liddell") == created


def test_a_name_another_account_has_in_another_case_gives_no_username(service: UserService) -> None:
    service.create(UserCreateRequest(username="ALICE", password=PASSWORD))
    identity = _by_email("alice@example.com").model_copy(update={"name": "alice"})

    created = service.sign_in_external(identity, auto_create=True)

    assert (created.email, created.username) == ("alice@example.com", None)
    assert service.sign_in_external(identity, auto_create=True).user_id == created.user_id
    assert service.get_by_username("alice").username == "ALICE"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "name",
    ["a@example.com", "x" * 65, "\u200b\u200b", "\ufe0f", "   ", "line\nbreak", None],
    ids=["at-sign", "too-long", "invisible", "variation-selector", "blank", "control", "none"],
)
def test_a_name_that_is_no_username_gives_no_username(service: UserService, name: str | None) -> None:
    by_email = service.sign_in_external(
        _by_email("one@example.com").model_copy(update={"name": name}), auto_create=True
    )
    by_id = service.sign_in_external(_by_id("u-2", "two@example.com", name=name), auto_create=True)

    assert (by_email.username, by_id.username) == (None, None)
    assert (by_email.email, by_id.email) == ("one@example.com", "two@example.com")


def test_id_mode_without_an_email_creates_an_account_with_the_name_as_its_username(service: UserService) -> None:
    created = service.sign_in_external(_by_id(email=None), auto_create=True)

    assert (created.username, created.email) == ("Alice", None)
    assert (created.is_admin, created.has_password, created.is_active) == (False, False, True)
    assert service.identity_owner(PROXY_PROVIDER, "u-1") == created.user_id
    assert service.get_by_username("alice") == service.get(created.user_id)
    # Signing in again resolves the account through its identity; a changed name renames nothing.
    again = service.sign_in_external(_by_id(email=None, name="Other"), auto_create=True)
    assert again.user_id == created.user_id
    assert service.get(created.user_id).username == "Alice"  # type: ignore[union-attr]


@pytest.mark.parametrize("name", [None, "a@example.com", "\u200b", "x" * 65, "Taken", "TAKEN"])
def test_id_mode_without_an_email_and_without_a_usable_name_is_refused(
    service: UserService, database: Database, name: str | None
) -> None:
    service.create(UserCreateRequest(username="Taken"))

    refused = _refusal(service, _by_id(email=None, name=name))

    assert refused.code == "no_identifier"
    assert refused.can_link is True
    assert _count(database, users_table) == 2  # `system` and the taken one
    assert _count(database, user_identities) == 0


def _rival_takes_the_name_after_we_checked(
    monkeypatch: pytest.MonkeyPatch, database: Database, name: str, **rival: Any
) -> None:
    """The first lookup of the username finds nobody; then another request creates an account with it."""
    real = UserQueries.get_by_username
    raced: list[bool] = []

    def lookup_then_lose_the_race(self: UserQueries, username: str) -> Any:
        found = real(self, username)
        if not raced and username == name:
            raced.append(True)
            UserService(database).create(UserCreateRequest(username=name, **{"password": PASSWORD, **rival}))
        return found

    monkeypatch.setattr(UserQueries, "get_by_username", lookup_then_lose_the_race)


@pytest.mark.parametrize("email", ["alice@example.com", None], ids=["with-email", "name-only"])
def test_a_password_account_taking_the_name_while_the_account_is_made_is_username_conflict(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch, email: str | None
) -> None:
    _rival_takes_the_name_after_we_checked(monkeypatch, database, "Alice")

    refused = _refusal(service, _by_id(email=email))

    assert refused.code == "username_conflict"
    assert _count(database, user_identities) == 0
    assert _count(database, users_table) == 2  # `system` and the rival


def test_a_username_taken_while_the_account_is_made_falls_back_to_the_email(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    _rival_takes_the_name_after_we_checked(monkeypatch, database, "Alice", password=None)

    created = service.sign_in_external(_by_id(), auto_create=True)

    assert (created.email, created.username) == ("alice@example.com", None)
    assert service.identity_owner(PROXY_PROVIDER, "u-1") == created.user_id
    assert service.get_by_username("alice").user_id != created.user_id  # type: ignore[union-attr]
    assert _count(database, users_table) == 3  # `system`, the rival and this account


def test_a_username_taken_while_the_account_is_made_refuses_an_identity_without_an_email(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    _rival_takes_the_name_after_we_checked(monkeypatch, database, "Alice", password=None)

    refused = _refusal(service, _by_id(email=None))

    assert refused.code == "no_identifier"
    assert _count(database, user_identities) == 0
    assert _count(database, users_table) == 2  # `system` and the rival


# --- link_external --------------------------------------------------------------------------------------------------


def test_link_external_links_with_the_accounts_credentials_and_is_idempotent(service: UserService) -> None:
    alice = _account(service)

    linked = service.link_external(_by_id(), "alice@example.com", PASSWORD)
    again = service.link_external(_by_id(), "alice@example.com", PASSWORD)

    assert linked.user_id == again.user_id == alice.user_id
    assert linked.last_login_at is not None
    assert len(service.list_identities(alice.user_id)) == 1
    assert service.sign_in_external(_by_id(), auto_create=False).user_id == alice.user_id


@pytest.mark.parametrize(
    ("email", "password"),
    [("alice@example.com", "WrongPassword123"), ("nobody@example.com", PASSWORD), ("not an email", PASSWORD)],
)
def test_link_external_refuses_wrong_credentials(service: UserService, email: str, password: str) -> None:
    _account(service)

    with pytest.raises(ExternalLinkRefused) as refused:
        service.link_external(_by_id(), email, password)

    assert refused.value.code == "invalid_credentials"
    assert service.identity_owner(PROXY_PROVIDER, "u-1") is None


@pytest.mark.parametrize("password", ["", PASSWORD])
def test_link_external_refuses_a_passwordless_account(service: UserService, password: str) -> None:
    service.create(UserCreateRequest(email="alice@example.com"))

    with pytest.raises(ExternalLinkRefused) as refused:
        service.link_external(_by_id(), "alice@example.com", password)

    assert refused.value.code == "invalid_credentials"


def test_link_external_refuses_the_system_account(service: UserService) -> None:
    system = service.get(SYSTEM_USER_ID)
    assert system is not None

    with pytest.raises(ExternalLinkRefused) as refused:
        service.link_external(_by_id(), system.email, "")

    assert refused.value.code == "invalid_credentials"


def test_link_external_refuses_an_inactive_account(service: UserService, database: Database) -> None:
    alice = _account(service)
    _set_inactive(database, alice.user_id)

    with pytest.raises(ExternalLinkRefused) as refused:
        service.link_external(_by_id(), "alice@example.com", PASSWORD)

    assert refused.value.code == "inactive"
    assert service.identity_owner(PROXY_PROVIDER, "u-1") is None


def test_link_external_refuses_an_identity_linked_to_another_account(service: UserService) -> None:
    alice = _account(service)
    _account(service, "bob@example.com")
    service.link_identity(alice.user_id, PROXY_PROVIDER, "u-1")

    with pytest.raises(ExternalLinkRefused) as refused:
        service.link_external(_by_id(), "bob@example.com", PASSWORD)

    assert refused.value.code == "already_linked"


def test_link_external_does_not_link_an_identity_that_names_its_account_by_email(service: UserService) -> None:
    _account(service)

    with pytest.raises(ExternalLinkRefused) as refused:
        service.link_external(_by_email("alice@example.com"), "alice@example.com", PASSWORD)

    assert refused.value.code == "not_linkable"


# --- The administrator's tools --------------------------------------------------------------------------------------


def test_link_identity_refusals(service: UserService) -> None:
    alice = _account(service)
    bob = _account(service, "bob@example.com")
    service.link_identity(alice.user_id, PROXY_PROVIDER, "u-1")

    with pytest.raises(UserNotFoundError):
        service.link_identity("nobody", PROXY_PROVIDER, "u-2")
    for provider, subject in [("", "u-2"), (PROXY_PROVIDER, ""), (PROXY_PROVIDER, "  "), (PROXY_PROVIDER, "x" * 256)]:
        with pytest.raises(ValueError, match="characters"):
            service.link_identity(bob.user_id, provider, subject)
    with pytest.raises(IdentityAlreadyLinkedError) as taken:
        service.link_identity(bob.user_id, PROXY_PROVIDER, "u-1")
    assert taken.value.owner_id == alice.user_id
    assert alice.user_id not in str(taken.value)
    assert service.list_identities(bob.user_id) == []


def test_link_identity_returns_the_identity_and_lists_oldest_first(service: UserService, database: Database) -> None:
    alice = _account(service)

    second = service.link_identity(alice.user_id, "https://issuer.example", "sub-1")
    first = service.link_identity(alice.user_id, PROXY_PROVIDER, "u-1", "Alice@Example.com")
    with database.begin(write=True) as conn:
        conn.execute(
            update(user_identities)
            .where(user_identities.c.identity_id == first.identity_id)
            .values(created_at="2020-01-01 00:00:00.000")
        )

    assert (first.user_id, first.email, first.last_login_at) == (alice.user_id, "Alice@example.com", None)
    assert second.email is None
    assert [identity.identity_id for identity in service.list_identities(alice.user_id)] == [
        first.identity_id,
        second.identity_id,
    ]


def test_unlink_identity_removes_only_that_accounts_identity_and_raises_the_token_epoch(service: UserService) -> None:
    alice = _account(service)
    bob = _account(service, "bob@example.com")
    mine = service.link_identity(alice.user_id, PROXY_PROVIDER, "u-1")
    theirs = service.link_identity(bob.user_id, PROXY_PROVIDER, "u-2")
    epoch = service.get(alice.user_id).token_epoch  # type: ignore[union-attr]

    with pytest.raises(IdentityNotFoundError):
        service.unlink_identity(alice.user_id, theirs.identity_id)
    with pytest.raises(IdentityNotFoundError):
        service.unlink_identity("nobody", mine.identity_id)
    assert service.get(alice.user_id).token_epoch == epoch  # type: ignore[union-attr]
    service.unlink_identity(alice.user_id, mine.identity_id)

    assert service.list_identities(alice.user_id) == []
    assert service.identity_owner(PROXY_PROVIDER, "u-2") == bob.user_id
    assert service.get(alice.user_id).token_epoch == epoch + 1  # type: ignore[union-attr]


def test_deleting_an_account_deletes_its_identities(service: UserService, database: Database) -> None:
    _account(service, "admin@example.com", is_admin=True)
    alice = _account(service)
    service.link_identity(alice.user_id, PROXY_PROVIDER, "u-1")

    service.delete(alice.user_id)

    assert _count(database, user_identities) == 0
    assert service.identity_owner(PROXY_PROVIDER, "u-1") is None


def test_changing_the_email_normalizes_it_and_raises_the_token_epoch(service: UserService) -> None:
    alice = _account(service)

    updated = service.update(alice.user_id, UserUpdateRequest(email="Alice@Example.COM"))

    assert updated.email == "Alice@example.com"
    assert updated.token_epoch == alice.token_epoch + 1
    assert service.get_by_email("Alice@example.com") is not None
    # The same email again changes nothing
    assert (
        service.update(alice.user_id, UserUpdateRequest(email="Alice@example.com")).token_epoch == updated.token_epoch
    )


def test_changing_the_email_refuses_a_duplicate_and_the_system_account(service: UserService) -> None:
    alice = _account(service)
    _account(service, "bob@example.com")

    with pytest.raises(ValueError, match="already exists"):
        service.update(alice.user_id, UserUpdateRequest(email="bob@example.com"))
    with pytest.raises(SystemUserProtectedError):
        service.update(SYSTEM_USER_ID, UserUpdateRequest(email="system2@example.com"))
    assert service.get(alice.user_id).email == "alice@example.com"  # type: ignore[union-attr]


# --- Accounts without a password ------------------------------------------------------------------------------------


def test_has_password_on_every_query_that_returns_an_account(service: UserService) -> None:
    with_password = _account(service)
    without = service.create(UserCreateRequest(email="bob@example.com"))

    assert without.has_password is False and with_password.has_password is True
    for user_id, expected in [(with_password.user_id, True), (without.user_id, False), (SYSTEM_USER_ID, False)]:
        assert service.get(user_id).has_password is expected  # type: ignore[union-attr]
        assert service.get_many([user_id])[user_id].has_password is expected
    assert {user.user_id: user.has_password for user in service.list_users()} == {
        with_password.user_id: True,
        without.user_id: False,
        SYSTEM_USER_ID: False,
    }
    assert service.get_by_email("bob@example.com").has_password is False  # type: ignore[union-attr]
    assert service.verify_credentials("alice@example.com", PASSWORD).has_password is True  # type: ignore[union-attr]


@pytest.mark.parametrize("password", ["", "anything"])
def test_authenticate_refuses_a_passwordless_account(service: UserService, password: str) -> None:
    service.create(UserCreateRequest(email="alice@example.com"))

    assert service.verify_credentials("alice@example.com", password) is None


def test_create_admin_refuses_no_password(service: UserService) -> None:
    with pytest.raises(ValueError, match="Password"):
        service.create_admin(UserCreateRequest(email="admin@example.com"))

    assert service.has_admin() is False


def test_create_admin_links_the_identity_in_the_same_transaction(service: UserService) -> None:
    admin = service.create_admin(UserCreateRequest(email="admin@example.com", password=PASSWORD), link=_by_id("a-1"))

    assert admin.is_admin is True
    assert service.identity_owner(PROXY_PROVIDER, "a-1") == admin.user_id


def test_create_admin_with_a_taken_identity_leaves_no_administrator(service: UserService, database: Database) -> None:
    alice = _account(service)
    service.link_identity(alice.user_id, PROXY_PROVIDER, "a-1")

    with pytest.raises(ValueError, match="linked"):
        service.create_admin(UserCreateRequest(email="admin@example.com", password=PASSWORD), link=_by_id("a-1"))

    assert service.has_admin() is False
    assert service.get_by_email("admin@example.com") is None
    assert _count(database, user_identities) == 1


def test_create_admin_does_not_link_an_identity_that_names_its_account_by_email(service: UserService) -> None:
    with pytest.raises(ValueError, match="nothing to link"):
        service.create_admin(
            UserCreateRequest(email="admin@example.com", password=PASSWORD), link=_by_email("admin@example.com")
        )

    assert service.has_admin() is False


def _lose_a_link_race(monkeypatch: pytest.MonkeyPatch, before: tuple[type, str], rival: Callable[[], object]) -> None:
    """The first call of `before` is followed by `rival` (another request linking the identity, which commits). The
    owner check of the request under test, made in its own transaction afterwards, still sees no owner, as on a server
    where the rival commits between that check and the insert: only the unique constraint stops the loser."""
    owner_type, owner_name = before
    real = getattr(owner_type, owner_name)
    real_owner = UserIdentityQueries.owner
    state = {"rival_started": False, "rival_done": False, "stale_served": False}

    def call_then_rival(*args: Any, **kwargs: Any) -> Any:
        result = real(*args, **kwargs)
        if not state["rival_started"]:
            state["rival_started"] = True
            rival()
            state["rival_done"] = True
        return result

    def stale_owner_check(self: UserIdentityQueries, provider: str, subject: str) -> Any:
        if state["rival_done"] and not state["stale_served"]:
            state["stale_served"] = True
            return None
        return real_owner(self, provider, subject)

    monkeypatch.setattr(owner_type, owner_name, call_then_rival)
    monkeypatch.setattr(UserIdentityQueries, "owner", stale_owner_check)


def test_a_concurrent_link_of_the_same_identity_ends_as_already_linked(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    alice = _account(service)
    bob = _account(service, "bob@example.com")
    _lose_a_link_race(
        monkeypatch,
        (UserQueries, "get"),
        lambda: UserService(database).link_identity(alice.user_id, PROXY_PROVIDER, "u-1"),
    )

    with pytest.raises(IdentityAlreadyLinkedError) as taken:
        service.link_identity(bob.user_id, PROXY_PROVIDER, "u-1")

    assert taken.value.owner_id == alice.user_id
    assert service.list_identities(bob.user_id) == []


@pytest.mark.parametrize("same_account", [True, False])
def test_a_concurrent_link_external_of_the_same_identity_resolves_on_the_second_run(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch, same_account: bool
) -> None:
    alice = _account(service)
    bob = _account(service, "bob@example.com")
    rival = alice if not same_account else bob
    _lose_a_link_race(
        monkeypatch,
        (UserService, "verify_credentials"),
        lambda: UserService(database).link_identity(rival.user_id, PROXY_PROVIDER, "u-1"),
    )

    if same_account:
        assert service.link_external(_by_id(), "bob@example.com", PASSWORD).user_id == bob.user_id
    else:
        with pytest.raises(ExternalLinkRefused) as refused:
            service.link_external(_by_id(), "bob@example.com", PASSWORD)
        assert refused.value.code == "already_linked"
    assert len(service.list_identities(rival.user_id)) == 1


def test_email_mode_without_an_email_is_refused_and_creates_nothing(service: UserService, database: Database) -> None:
    identity = ExternalIdentity(provider=PROXY_PROVIDER, subject="raw-subject", by_email=True)

    refused = _refusal(service, identity)

    assert refused.code == "email_missing"
    assert _count(database, users_table) == 1  # `system`


def test_verify_credentials_records_no_login_and_record_login_does(service: UserService) -> None:
    alice = _account(service)

    assert service.verify_credentials("alice@example.com", "WrongPassword123") is None
    verified = service.verify_credentials("alice@example.com", PASSWORD)

    assert verified is not None and verified.user_id == alice.user_id
    assert service.get(alice.user_id).last_login_at is None  # type: ignore[union-attr]
    recorded = service.record_login(verified)
    assert recorded.last_login_at is not None
    assert service.get(alice.user_id).last_login_at == recorded.last_login_at  # type: ignore[union-attr]


@pytest.mark.parametrize("password", ["", "anything"])
def test_verify_credentials_refuses_a_passwordless_account(service: UserService, password: str) -> None:
    service.create(UserCreateRequest(email="alice@example.com"))

    assert service.verify_credentials("alice@example.com", password) is None


# --- what changes while a password is checked, or between two reads -----------------------------------------------------


def _during_the_password_check(monkeypatch: pytest.MonkeyPatch, change: Callable[[], object]) -> None:
    """`change` commits while the (slow) password check of the request under test runs."""
    real = users_default.verify_password

    def check_then_change(password: str, password_hash: str) -> bool:
        matches = real(password, password_hash)
        monkeypatch.setattr(users_default, "verify_password", real)
        change()
        return matches

    monkeypatch.setattr(users_default, "verify_password", check_then_change)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (UserUpdateRequest(password="AnotherPassword123"), "invalid_credentials"),
        (UserUpdateRequest(email="moved@example.com"), "invalid_credentials"),
        (UserUpdateRequest(is_active=False), "inactive"),
    ],
    ids=["password-reset", "email-changed", "deactivated"],
)
def test_link_external_links_nothing_when_the_account_changes_during_the_password_check(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch, change: UserUpdateRequest, code: str
) -> None:
    alice = _account(service)
    _during_the_password_check(monkeypatch, lambda: UserService(database).update(alice.user_id, change))

    with pytest.raises(ExternalLinkRefused) as refused:
        service.link_external(_by_id(), "alice@example.com", PASSWORD)

    assert refused.value.code == code
    assert service.list_identities(alice.user_id) == []


def test_an_unlink_during_a_sign_in_does_not_sign_the_identity_in(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    alice = _account(service)
    identity_id = service.link_identity(alice.user_id, PROXY_PROVIDER, "u-1").identity_id
    real = UserIdentityQueries.get_by_subject

    def read_then_lose_the_link(self: UserIdentityQueries, provider: str, subject: str) -> Any:
        found = real(self, provider, subject)
        monkeypatch.setattr(UserIdentityQueries, "get_by_subject", real)
        UserService(database).unlink_identity(alice.user_id, identity_id)
        return found

    monkeypatch.setattr(UserIdentityQueries, "get_by_subject", read_then_lose_the_link)

    assert _refusal(service, _by_id(), auto_create=False).code == "not_linked"


# --- an existing account the proxy names by its username ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("subject", "name", "email"),
    [
        ("alice", None, "proxy@example.com"),
        ("u-1", "ALICE", "proxy@example.com"),
        ("u-1", "alice", None),
        ("Alice", "Alice Liddell", "proxy@example.com"),
    ],
    ids=["by-id", "by-name", "without-email", "by-id-with-another-name"],
)
def test_an_identity_that_names_an_existing_password_account_is_refused_until_linked(
    service: UserService, database: Database, subject: str, name: str | None, email: str | None
) -> None:
    alice = service.create(UserCreateRequest(username="Alice", email="alice@example.com", password=PASSWORD))
    identity = _by_id(subject, email, name=name)

    refused = _refusal(service, identity)

    assert (refused.code, refused.can_link) == ("username_conflict", True)
    assert _count(database, users_table) == 2  # `system` and Alice
    assert service.link_external(identity, "alice", PASSWORD).user_id == alice.user_id
    assert service.sign_in_external(identity, auto_create=True).user_id == alice.user_id


@pytest.mark.parametrize("linked", [True, False], ids=["already-linked", "without-password"])
def test_a_name_shared_with_an_account_of_the_proxys_does_not_refuse_a_new_person(
    service: UserService, linked: bool
) -> None:
    holder = service.create(UserCreateRequest(username="Alice", password=PASSWORD if linked else None))
    if linked:
        service.link_identity(holder.user_id, PROXY_PROVIDER, "u-0")

    created = service.sign_in_external(_by_id(), auto_create=True)

    assert created.user_id != holder.user_id
    assert (created.username, created.email) == (None, "alice@example.com")


# --- two first sign-ins of one person ------------------------------------------------------------------------------


@pytest.mark.parametrize("email", ["alice@example.com", None], ids=["with-email", "name-only"])
def test_a_first_sign_in_that_loses_to_the_same_persons_resolves_to_that_account(
    service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch, email: str | None
) -> None:
    identity = _by_id(email=email)
    real = UserIdentityQueries.get_by_subject
    winner: list[UserDTO] = []

    def other_request_wins_after_our_read(self: UserIdentityQueries, provider: str, subject: str) -> Any:
        found = real(self, provider, subject)
        monkeypatch.setattr(UserIdentityQueries, "get_by_subject", real)
        winner.append(UserService(database).sign_in_external(identity, auto_create=True))
        return found

    monkeypatch.setattr(UserIdentityQueries, "get_by_subject", other_request_wins_after_our_read)

    assert service.sign_in_external(identity, auto_create=True).user_id == winner[0].user_id
    assert _count(database, users_table) == 2  # `system` and the one account
