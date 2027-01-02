"""Tests for user service."""

import builtins
import threading

import pytest
from pydantic import ValidationError
from sqlalchemy import insert, select, update

from invokeai.app.services.project_records.project_records_default import ProjectRecordsStorage
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.queries.base import IN_CHUNK
from invokeai.app.services.shared.database.schema.boards import boards
from invokeai.app.services.shared.database.schema.media_references import media_references
from invokeai.app.services.shared.database.schema.projects import project_workspaces, projects
from invokeai.app.services.shared.database.schema.users import users as users_table
from invokeai.app.services.users import users_default
from invokeai.app.services.users.users_common import (
    MAX_EMAIL_LENGTH,
    SYSTEM_USER_ID,
    UserCreateRequest,
    UserUpdateRequest,
    normalize_username,
)
from invokeai.app.services.users.users_default import UserService


@pytest.fixture
def user_service(database: Database) -> UserService:
    """Create a user service for testing."""
    return UserService(database)


@pytest.mark.parametrize("vault_directory_exists", [False, True])
def test_user_deletion_is_independent_of_unavailable_remote_vault(
    database, tmp_path, monkeypatch, vault_directory_exists
):
    remote_dir = tmp_path / "remote_workers"
    if vault_directory_exists:
        remote_dir.mkdir()
    service = UserService(database, remote_worker_root=tmp_path)
    leaving = service.create(UserCreateRequest(email="leave@example.com", password="TestPassword123")).user_id
    original_import = builtins.__import__
    attempted = []

    def track_import(name, *args, **kwargs):
        if name == "invokeai.app.invocations.remote_worker.credential_vault":
            attempted.append(name)
            raise ImportError("Remote vault unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", track_import)
    service.delete(leaving)

    assert service.get(leaving) is None
    assert bool(attempted) == vault_directory_exists
    assert remote_dir.exists() == vault_directory_exists
    assert not list(remote_dir.glob("*"))


def test_deleted_user_vault_cleanup_is_installation_and_account_scoped(database, tmp_path, monkeypatch):
    from invokeai.app.invocations.remote_worker import credential_vault as vault

    path = vault.vault_path_for_root(tmp_path)
    monkeypatch.setattr(vault, "_vault_path", lambda: path)
    service = UserService(database, remote_worker_root=tmp_path)
    leaving = service.create(UserCreateRequest(email="leave@example.com", password="TestPassword123")).user_id
    staying = service.create(UserCreateRequest(email="stay@example.com", password="TestPassword123")).user_id
    for user_id in (leaving, staying):
        vault.save_credentials(user_id, "http://worker", "worker@example.test", "secret")
        vault.save_settings(user_id, {"enabled": True})
    retained = vault._read()[staying]

    service.delete(leaving)

    assert service.get(leaving) is None
    assert vault._read() == {staying: retained}


def test_vault_cleanup_failure_does_not_undo_account_deletion(database, tmp_path):
    from invokeai.app.invocations.remote_worker import credential_vault as vault

    path = vault.vault_path_for_root(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"unreadable vault")
    service = UserService(database, remote_worker_root=tmp_path)
    leaving = service.create(UserCreateRequest(email="leave@example.com", password="TestPassword123")).user_id

    service.delete(leaving)

    assert service.get(leaving) is None
    assert path.read_bytes() == b"unreadable vault"


def test_create_user(user_service: UserService):
    """Test creating a user."""
    user_data = UserCreateRequest(
        email="test@example.com",
        username="Test User",
        password="TestPassword123",
        is_admin=False,
    )

    user = user_service.create(user_data)

    assert user.email == "test@example.com"
    assert user.username == "Test User"
    assert user.is_admin is False
    assert user.is_active is True
    assert user.user_id is not None


def test_create_user_weak_password(user_service: UserService):
    """Test creating a user with weak password fails when strict checking is enabled."""
    user_data = UserCreateRequest(
        email="test@example.com",
        username="Test User",
        password="weak",
        is_admin=False,
    )

    with pytest.raises(ValueError, match="at least 8 characters"):
        user_service.create(user_data, strict_password_checking=True)


def test_create_user_weak_password_non_strict(user_service: UserService):
    """Test creating a user with weak password succeeds when strict checking is disabled."""
    user_data = UserCreateRequest(
        email="weakpass@example.com",
        username="Test User",
        password="weak",
        is_admin=False,
    )

    user = user_service.create(user_data, strict_password_checking=False)
    assert user.email == "weakpass@example.com"


def test_create_duplicate_user(user_service: UserService):
    """Test creating a duplicate user."""
    user_data = UserCreateRequest(
        email="test@example.com",
        username="Test User",
        password="TestPassword123",
        is_admin=False,
    )

    user_service.create(user_data)

    with pytest.raises(ValueError, match="already exists"):
        user_service.create(user_data)


def test_get_user(user_service: UserService):
    """Test getting a user by ID."""
    user_data = UserCreateRequest(
        email="test@example.com",
        username="Test User",
        password="TestPassword123",
    )

    created_user = user_service.create(user_data)
    retrieved_user = user_service.get(created_user.user_id)

    assert retrieved_user is not None
    assert retrieved_user.user_id == created_user.user_id
    assert retrieved_user.email == created_user.email


def test_get_nonexistent_user(user_service: UserService):
    """Test getting a nonexistent user."""
    user = user_service.get("nonexistent-id")
    assert user is None


def test_get_user_by_email(user_service: UserService):
    """Test getting a user by email."""
    user_data = UserCreateRequest(
        email="test@example.com",
        username="Test User",
        password="TestPassword123",
    )

    created_user = user_service.create(user_data)
    retrieved_user = user_service.get_by_email("test@example.com")

    assert retrieved_user is not None
    assert retrieved_user.user_id == created_user.user_id
    assert retrieved_user.email == "test@example.com"


def test_update_user(user_service: UserService):
    """Test updating a user."""
    user_data = UserCreateRequest(
        email="test@example.com",
        username="Test User",
        password="TestPassword123",
    )

    user = user_service.create(user_data)

    updates = UserUpdateRequest(
        username="Updated Name",
        is_admin=True,
    )

    updated_user = user_service.update(user.user_id, updates)

    assert updated_user.username == "Updated Name"
    assert updated_user.is_admin is True


def test_delete_user(user_service: UserService):
    """Test deleting a user."""
    user_data = UserCreateRequest(
        email="test@example.com",
        username="Test User",
        password="TestPassword123",
    )

    user = user_service.create(user_data)
    user_service.delete(user.user_id)

    retrieved_user = user_service.get(user.user_id)
    assert retrieved_user is None


def test_delete_user_drops_every_members_workspace_references_in_their_projects(
    user_service: UserService, database: Database
):
    """A member's workspace in a departing owner's project cascades with it; its references must not outlive it."""
    owner = user_service.create(UserCreateRequest(email="owner@example.com", password="TestPassword123")).user_id
    member = user_service.create(UserCreateRequest(email="member@example.com", password="TestPassword123")).user_id
    with database.begin(write=True) as conn:
        conn.execute(insert(boards).values(board_id="inbox", board_name="P", user_id=owner))
        conn.execute(insert(projects).values(project_id="p", user_id=owner, name="P", data="{}", board_id="inbox"))
        conn.execute(insert(project_workspaces).values(project_id="p", user_id=member, data="{}"))
        conn.execute(
            insert(media_references).values(
                owner_kind="project_workspace", user_id=member, owner_id="p", media_kind="image", media_name="a.png"
            )
        )

    user_service.delete(owner)

    with database.begin(write=False) as conn:
        assert conn.execute(select(media_references.c.owner_kind)).all() == []


def test_delete_user_drops_references_only_of_documents_that_cascade(user_service: UserService, database: Database):
    leaving = user_service.create(UserCreateRequest(email="leaving@example.com", password="TestPassword123")).user_id
    staying = user_service.create(UserCreateRequest(email="staying@example.com", password="TestPassword123")).user_id
    kinds = ("project", "project_workspace", "client_state", "workflow", "quarantined_project")
    with database.begin(write=True) as conn:
        conn.execute(
            insert(media_references),
            [
                {"owner_kind": kind, "user_id": user, "owner_id": "owner", "media_kind": "image", "media_name": "a.png"}
                for kind in kinds
                for user in (leaving, staying)
            ],
        )

    user_service.delete(leaving)

    with database.begin(write=False) as conn:
        remaining = {
            (user_id, kind)
            for user_id, kind in conn.execute(select(media_references.c.user_id, media_references.c.owner_kind))
        }
    assert remaining == {(leaving, "quarantined_project"), (leaving, "workflow")} | {(staying, kind) for kind in kinds}


def test_delete_user_moves_its_boards_out_of_the_projects_that_go_with_it(
    user_service: UserService, database: Database
):
    leaving = user_service.create(UserCreateRequest(email="leaving@example.com", password="TestPassword123")).user_id
    staying = user_service.create(UserCreateRequest(email="staying@example.com", password="TestPassword123")).user_id
    projects = ProjectRecordsStorage(database)
    theirs = projects.create(leaving, "Leaving", {})
    kept = projects.create(staying, "Staying", {})

    user_service.delete(leaving)

    with database.begin(write=False) as conn:
        membership = dict(conn.execute(select(boards.c.board_id, boards.c.project_id)).all())
    # The account's boards stay, for admins, in no project; nobody else's move.
    assert membership == {theirs.board_id: None, kept.board_id: kept.project_id}


def test_an_account_created_meanwhile_with_the_same_email_is_refused(
    user_service: UserService, database: Database, monkeypatch: pytest.MonkeyPatch
):
    """The email is checked before the password is hashed, which takes a while; the unique key decides."""
    real_hash_password = users_default.hash_password

    def hash_while_someone_else_signs_up(password: str) -> str:
        with database.begin(write=True) as conn:
            conn.execute(insert(users_table).values(user_id="first", email="taken@example.com", password_hash="hash"))
        return real_hash_password(password)

    monkeypatch.setattr(users_default, "hash_password", hash_while_someone_else_signs_up)

    with pytest.raises(ValueError, match="already exists") as refused:
        user_service.create(UserCreateRequest(email="taken@example.com", password="TestPassword123"))

    # Neutral: no database error text reaches the caller.
    assert str(refused.value) == "A user with that username or email already exists"
    assert [user.user_id for user in user_service.list_users() if user.email == "taken@example.com"] == ["first"]


def test_authenticate_valid_credentials(user_service: UserService):
    """Test authenticating with valid credentials."""
    user_data = UserCreateRequest(
        email="test@example.com",
        username="Test User",
        password="TestPassword123",
    )

    user_service.create(user_data)
    authenticated_user = user_service.authenticate("test@example.com", "TestPassword123")

    assert authenticated_user is not None
    assert authenticated_user.email == "test@example.com"
    assert authenticated_user.last_login_at is not None


def test_a_login_is_recorded_on_that_account_only(user_service: UserService):
    user_service.create(UserCreateRequest(email="first@example.com", password="TestPassword123"))
    second = user_service.create(UserCreateRequest(email="second@example.com", password="TestPassword123"))

    logged_in = user_service.authenticate("first@example.com", "TestPassword123")

    assert logged_in is not None
    first = user_service.get(logged_in.user_id)
    assert first is not None and first.last_login_at == logged_in.last_login_at
    unchanged = user_service.get(second.user_id)
    assert unchanged is not None and unchanged.last_login_at is None


def test_authenticate_invalid_password(user_service: UserService):
    """Test authenticating with invalid password."""
    user_data = UserCreateRequest(
        email="test@example.com",
        username="Test User",
        password="TestPassword123",
    )

    user_service.create(user_data)
    authenticated_user = user_service.authenticate("test@example.com", "WrongPassword")

    assert authenticated_user is None


def test_authenticate_nonexistent_user(user_service: UserService):
    """Test authenticating nonexistent user."""
    authenticated_user = user_service.authenticate("nonexistent@example.com", "TestPassword123")
    assert authenticated_user is None


def test_has_admin(user_service: UserService):
    """Test checking if admin exists."""
    assert user_service.has_admin() is False

    user_data = UserCreateRequest(
        email="admin@example.com",
        username="Admin User",
        password="AdminPassword123",
        is_admin=True,
    )

    user_service.create(user_data)
    assert user_service.has_admin() is True


def test_create_admin(user_service: UserService):
    """Test creating an admin user."""
    user_data = UserCreateRequest(
        email="admin@example.com",
        username="Admin User",
        password="AdminPassword123",
    )

    admin = user_service.create_admin(user_data)

    assert admin.is_admin is True
    assert admin.email == "admin@example.com"


def test_create_admin_when_exists(user_service: UserService):
    """Test creating admin when one already exists."""
    user_service.create_admin(
        UserCreateRequest(
            email="admin@example.com",
            username="Admin User",
            password="AdminPassword123",
        )
    )

    # A *different* email, so this exercises the admin guard rather than the unique-email one.
    with pytest.raises(ValueError, match="Admin user already exists"):
        user_service.create_admin(
            UserCreateRequest(
                email="second-admin@example.com",
                username="Second Admin",
                password="AdminPassword123",
            )
        )


def test_concurrent_create_admin_creates_exactly_one_admin(user_service: UserService, monkeypatch):
    """Two concurrent `POST /auth/setup` requests must not both create an administrator.

    The route is unauthenticated during the first-run window and runs in the threadpool, so the
    two requests really do interleave. Checking has_admin() in its own transaction before the
    INSERT leaves a window in which both callers see no admin and both create one; the loser then
    holds a persistent admin account instead of getting the intended 400.

    The barrier models that interleaving deterministically: it releases both threads only once
    both have passed every step preceding the write.
    """
    barrier = threading.Barrier(2, timeout=30)
    real_hash_password = users_default.hash_password

    def synchronized_hash_password(password: str) -> str:
        barrier.wait()
        return real_hash_password(password)

    monkeypatch.setattr(users_default, "hash_password", synchronized_hash_password)

    results: dict[int, object] = {}

    def attempt(index: int) -> None:
        try:
            results[index] = user_service.create_admin(
                UserCreateRequest(
                    email=f"admin{index}@example.com",
                    username=f"Admin {index}",
                    password="AdminPassword123",
                )
            )
        except ValueError as exc:
            results[index] = exc

    threads = [threading.Thread(target=attempt, args=(index,)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()

    created = [result for result in results.values() if not isinstance(result, ValueError)]
    rejected = [result for result in results.values() if isinstance(result, ValueError)]

    assert len(created) == 1, f"Both requests created an administrator: {results}"
    assert len(rejected) == 1
    assert "Admin user already exists" in str(rejected[0])
    assert user_service.count_admins() == 1


def test_list_users(user_service: UserService):
    """Test listing users."""
    for i in range(5):
        user_data = UserCreateRequest(
            email=f"test{i}@example.com",
            username=f"Test User {i}",
            password="TestPassword123",
        )
        user_service.create(user_data)

    # Every database starts with the system account.
    users = user_service.list_users()
    assert SYSTEM_USER_ID in {user.user_id for user in users}
    assert len(users) == 6

    limited_users = user_service.list_users(limit=2)
    assert len(limited_users) == 2


def test_list_users_lists_newest_first(user_service: UserService, database: Database):
    created = {
        user_service.create(UserCreateRequest(email=f"user{day}@example.com", password="TestPassword123")).user_id: day
        for day in (2, 3, 1)
    }
    with database.begin(write=True) as conn:
        for user_id, day in created.items():
            conn.execute(
                update(users_table)
                .where(users_table.c.user_id == user_id)
                .values(created_at=f"2099-01-0{day} 00:00:00.000")
            )

    listed = [user.email for user in user_service.list_users(limit=3)]

    assert listed == ["user3@example.com", "user2@example.com", "user1@example.com"]


def test_get_many_returns_users_keyed_by_id(user_service: UserService):
    """Batch lookup: dedups input, keys by user_id, and omits unknown ids."""
    created = [
        user_service.create(
            UserCreateRequest(
                email=f"batch{index}@example.com",
                username=f"Batch User {index}",
                password="TestPassword123",
            )
        )
        for index in range(3)
    ]

    requested = [created[0].user_id, created[1].user_id, created[0].user_id, "does-not-exist"]
    users = user_service.get_many(requested)

    assert set(users) == {created[0].user_id, created[1].user_id}
    assert users[created[0].user_id].email == "batch0@example.com"
    assert users[created[1].user_id].username == "Batch User 1"


def test_get_many_agrees_with_get_after_a_password_rotation(user_service: UserService):
    """Every projection that yields a `UserDTO` must select the same columns.

    `get_many` selected all of them but `token_epoch`, so the DTO fell back to the model
    default of 0 — the value a never-rotated account has, which makes a revoked epoch
    indistinguishable from a fresh one in any caller that reads it from a bulk lookup.
    """
    user = user_service.create(
        UserCreateRequest(email="rotated@example.com", username="Rotated", password="TestPassword123")
    )
    user_service.update(user.user_id, UserUpdateRequest(password="DifferentPassword456"))

    single = user_service.get(user.user_id)
    assert single is not None
    assert single.token_epoch > 0, "precondition: rotating the password advances the epoch"
    assert user_service.get_many([user.user_id])[user.user_id] == single


def test_get_many_with_no_ids_returns_empty(user_service: UserService):
    assert user_service.get_many([]) == {}


def test_get_many_chunks_beyond_sqlite_parameter_limit(user_service: UserService):
    """More ids than SQLite's bound-parameter limit must not raise."""
    user = user_service.create(
        UserCreateRequest(email="chunked@example.com", username="Chunked", password="TestPassword123")
    )
    ids = [f"missing-{index}" for index in range(IN_CHUNK * 2 + 5)] + [user.user_id]

    users = user_service.get_many(ids)

    assert set(users) == {user.user_id}


def test_an_address_at_a_special_use_domain_is_accepted_up_to_the_longest_address() -> None:
    domain = "@studio.local"
    longest = "a" * (MAX_EMAIL_LENGTH - len(domain)) + domain

    assert UserCreateRequest(email=longest, password="TestPassword123").email == longest
    with pytest.raises(ValidationError, match=f"at most {MAX_EMAIL_LENGTH} characters"):
        UserCreateRequest(email="a" + longest, password="TestPassword123")


# --- Username or email ----------------------------------------------------------------------------------------------


def test_an_account_needs_a_username_or_an_email(user_service: UserService) -> None:
    only_username = user_service.create(UserCreateRequest(username="Solo", password="TestPassword123"))
    only_email = user_service.create(UserCreateRequest(email="mail@example.com", password="TestPassword123"))
    both = user_service.create(UserCreateRequest(username="Both", email="both@example.com", password="TestPassword123"))

    assert (only_username.username, only_username.email) == ("Solo", None)
    assert (only_email.username, only_email.email) == (None, "mail@example.com")
    assert (both.username, both.email) == ("Both", "both@example.com")
    with pytest.raises(ValueError, match="username or an email"):
        user_service.create(UserCreateRequest(password="TestPassword123"))
    # Blank means none.
    with pytest.raises(ValueError, match="username or an email"):
        user_service.create(UserCreateRequest(username="  ", email="", password="TestPassword123"))
    # The first administrator is made the same way.
    admin = user_service.create_admin(UserCreateRequest(username="Root", password="TestPassword123"))
    assert admin.is_admin and admin.email is None


@pytest.mark.parametrize(
    ("username", "message"),
    [
        ("a@b", "cannot contain @"),
        ("ana\uff20example.com", "cannot contain @"),
        ("x" * 65, "at most 64"),
        ("😀" * 65, "at most 64"),
        ("tab\there", "control, invisible"),
        ("line\u2028break", "control, invisible"),
        ("para\u2029graph", "control, invisible"),
        ("private\ue000use", "control, invisible"),
        ("Admin\u200b", "control, invisible"),
        ("\u202eAna", "control, invisible"),
        ("soft\u00adhyphen", "control, invisible"),
        # NFKC maps U+3164 to U+1160, a Hangul filler that is refused as invisible.
        ("\u3164", "control, invisible"),
        ("A\ufe0f", "control, invisible"),
        ("\u2800name", "control, invisible"),
        ("grapheme\u034fjoiner", "control, invisible"),
        ("khmer\u17b4", "control, invisible"),
        ("mongolian\u180b", "control, invisible"),
        ("tag\U000e0100", "control, invisible"),
        ("\u0378x", "control, invisible"),
        ("\u0301", "needs a letter"),
    ],
)
def test_a_username_that_is_not_one_is_refused_with_its_reason(
    user_service: UserService, username: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        normalize_username(username)
    with pytest.raises(ValidationError, match=message):
        UserCreateRequest(username=username, password="TestPassword123")
    with pytest.raises(ValidationError, match=message):
        UserUpdateRequest(username=username)


def test_a_lone_surrogate_is_no_username_character() -> None:
    # The request types refuse it earlier; the rule itself does too (category Cs).
    with pytest.raises(ValueError, match="control, invisible"):
        normalize_username("ab\ud800c")


def test_a_username_is_normalized_and_its_longest_form_is_kept() -> None:
    assert normalize_username("  Pat Lee  ") == "Pat Lee"
    assert normalize_username("Pat\t") == "Pat"
    assert normalize_username("Ana  B") == "Ana B"
    assert normalize_username("Ana\u00a0\u2003B") == "Ana B"
    # The one space separator NFKC leaves as it is.
    assert normalize_username("Ana\u1680B") == "Ana B"
    assert normalize_username("Ａdmin") == "Admin"
    # NFD and NFC are one name.
    assert normalize_username("Jose\u0301") == "José" == normalize_username("José")
    assert normalize_username("é" * 64) == "é" * 64
    assert normalize_username("😀" * 64) == "😀" * 64
    # Numbers and punctuation are names.
    assert normalize_username("1234") == "1234"
    assert normalize_username("... ") == "..."


def test_a_username_is_unique_ignoring_case_and_compatibility_forms(user_service: UserService) -> None:
    user_service.create(UserCreateRequest(username="Åsa", email="asa@example.com", password="TestPassword123"))
    user_service.create(UserCreateRequest(username="Admin", password="TestPassword123"))

    with pytest.raises(ValueError, match="username åSA already exists"):
        user_service.create(UserCreateRequest(username="åSA", password="TestPassword123"))
    with pytest.raises(ValueError, match="username Admin already exists"):
        user_service.create(UserCreateRequest(username="Ａdmin", password="TestPassword123"))
    with pytest.raises(ValueError, match="email asa@example.com already exists"):
        user_service.create(UserCreateRequest(username="Other", email="asa@example.com", password="TestPassword123"))
    found = user_service.get_by_username("ÅSA")
    assert found is not None and found.username == "Åsa"


def test_the_system_account_keeps_its_name(user_service: UserService) -> None:
    system = user_service.get(SYSTEM_USER_ID)

    assert system is not None and system.username == "System" and system.email == "system@system.invokeai"


def test_an_account_signs_in_by_username_ignoring_case_or_by_email(user_service: UserService) -> None:
    user = user_service.create(UserCreateRequest(username="Pat", email="Pat@Example.COM", password="TestPassword123"))
    only_username = user_service.create(UserCreateRequest(username="Solo Lee", password="TestPassword123"))

    for identifier in ("Pat", "pat", "  PAT ", "Pat@example.com", "Pat@EXAMPLE.com", "ｐａｔ"):
        found = user_service.authenticate(identifier, "TestPassword123")
        assert found is not None and found.user_id == user.user_id, identifier
    # Its normalized form finds a username with a space too.
    solo = user_service.authenticate("SOLO\u00a0 LEE", "TestPassword123")
    assert solo is not None and solo.user_id == only_username.user_id
    assert user_service.authenticate("Pat", "wrong") is None
    assert user_service.authenticate("nobody", "TestPassword123") is None
    assert user_service.authenticate("nobody@example.com", "TestPassword123") is None
    assert user_service.authenticate("not an email@", "TestPassword123") is None
    assert user_service.authenticate("", "TestPassword123") is None


def test_every_way_to_fail_a_sign_in_checks_one_password_hash(
    user_service: UserService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a failure costs must not tell an unknown account from a wrong password."""
    pat = user_service.create(UserCreateRequest(username="Pat", email="pat@example.com", password="TestPassword123"))
    real_hash = user_service._queries.users.get_password_hash(pat.user_id)
    assert real_hash is not None
    users_default._dummy_hash.cache_clear()
    checks: list[str] = []
    real_verify = users_default.verify_password

    def counting_verify(password: str, password_hash: str) -> bool:
        checks.append(password_hash)
        return real_verify(password, password_hash)

    monkeypatch.setattr(users_default, "verify_password", counting_verify)

    failures = {
        "wrong password": ("Pat", "wrong"),
        "unknown username": ("nobody", "TestPassword123"),
        "unknown email": ("nobody@example.com", "TestPassword123"),
        "invalid username": ("\u200b", "TestPassword123"),
        "invalid email": ("not an email@", "TestPassword123"),
        "blank": ("   ", "TestPassword123"),
        "system username": ("System", "x"),
        "system email": ("system@system.invokeai", "x"),
    }
    for name, (identifier, password) in failures.items():
        checks.clear()
        assert user_service.authenticate(identifier, password) is None, name
        assert len(checks) == 1, name
        # A hash of the cost every account's has: a cheaper check would tell the failures apart by time.
        assert checks[0].startswith("$2") and checks[0].split("$")[2] == real_hash.split("$")[2], name
    # A success checks the account's own hash once.
    checks.clear()
    assert user_service.authenticate("pat", "TestPassword123") is not None
    assert checks == [real_hash]


def test_verify_password_checks_by_account_without_recording_a_login(user_service: UserService) -> None:
    user = user_service.create(UserCreateRequest(username="Pat", password="TestPassword123"))

    assert user_service.verify_password(user.user_id, "TestPassword123") is True
    assert user_service.verify_password(user.user_id, "wrong") is False
    assert user_service.verify_password("nobody", "TestPassword123") is False
    after = user_service.get(user.user_id)
    assert after is not None and after.last_login_at is None


def test_an_account_can_change_or_clear_one_identifier_while_it_keeps_the_other(user_service: UserService) -> None:
    user = user_service.create(UserCreateRequest(username="Pat", email="pat@example.com", password="TestPassword123"))

    cleared = user_service.update(user.user_id, UserUpdateRequest(clear_email=True))
    assert (cleared.username, cleared.email) == ("Pat", None)
    # None leaves a field as it is.
    assert user_service.update(user.user_id, UserUpdateRequest(is_admin=False)).username == "Pat"
    gained = user_service.update(user.user_id, UserUpdateRequest(email="new@example.com", clear_username=True))
    assert (gained.username, gained.email) == (None, "new@example.com")
    renamed = user_service.update(user.user_id, UserUpdateRequest(username="Patricia"))
    assert (renamed.username, renamed.email) == ("Patricia", "new@example.com")
    assert user_service.get_by_username("pat") is None
    assert user_service.authenticate("patricia", "TestPassword123") is not None
    assert user_service.authenticate("new@example.com", "TestPassword123") is not None


def test_an_update_that_sets_and_clears_a_field_or_names_an_unknown_one_is_refused() -> None:
    with pytest.raises(ValidationError, match="both set and clear the username"):
        UserUpdateRequest(username="Pat", clear_username=True)
    with pytest.raises(ValidationError, match="both set and clear the email"):
        UserUpdateRequest(email="a@example.com", clear_email=True)
    with pytest.raises(ValidationError, match="display_name"):
        UserUpdateRequest(display_name="Pat")  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="display_name"):
        UserCreateRequest(display_name="Pat", username="Pat", password="x")  # type: ignore[call-arg]


def test_an_account_cannot_lose_its_last_identifier(user_service: UserService) -> None:
    user = user_service.create(UserCreateRequest(username="Pat", password="TestPassword123"))
    mail = user_service.create(UserCreateRequest(email="mail@example.com", password="TestPassword123"))

    with pytest.raises(ValueError, match="username or an email"):
        user_service.update(user.user_id, UserUpdateRequest(clear_username=True))
    with pytest.raises(ValueError, match="username or an email"):
        user_service.update(mail.user_id, UserUpdateRequest(clear_email=True))
    with pytest.raises(ValueError, match="username or an email"):
        user_service.update(user.user_id, UserUpdateRequest(clear_username=True, clear_email=True))
    after = user_service.get(user.user_id)
    assert after is not None and after.username == "Pat"
    # Swapping one for the other in one request is fine.
    swapped = user_service.update(user.user_id, UserUpdateRequest(clear_username=True, email="swap@example.com"))
    assert (swapped.username, swapped.email) == (None, "swap@example.com")


def test_renaming_to_a_taken_username_or_email_changes_nothing(user_service: UserService) -> None:
    taken = user_service.create(
        UserCreateRequest(username="Taken", email="taken@example.com", password="TestPassword123")
    )
    user = user_service.create(UserCreateRequest(username="Pat", email="pat@example.com", password="TestPassword123"))

    with pytest.raises(ValueError, match="username tAKEN already exists"):
        user_service.update(user.user_id, UserUpdateRequest(username="tAKEN"))
    with pytest.raises(ValueError, match="email taken@example.com already exists"):
        user_service.update(user.user_id, UserUpdateRequest(email="taken@example.com"))
    # Its own name, in another case, is not a collision.
    assert user_service.update(user.user_id, UserUpdateRequest(username="PAT")).username == "PAT"
    unchanged = user_service.get(user.user_id)
    assert unchanged is not None and unchanged.email == "pat@example.com"
    assert user_service.get_by_username("taken") == taken


def test_a_rename_that_loses_a_race_on_the_unique_key_is_refused_without_database_text(
    user_service: UserService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checks read before the write; the unique constraint decides when another request got there between."""
    user_service.create(UserCreateRequest(username="Taken", password="TestPassword123"))
    user = user_service.create(UserCreateRequest(username="Pat", password="TestPassword123"))
    monkeypatch.setattr(UserService, "_assert_identifiers", lambda *_: None)

    with pytest.raises(ValueError) as refused:
        user_service.update(user.user_id, UserUpdateRequest(username="TAKEN"))

    assert str(refused.value) == "A user with that username or email already exists"
    after = user_service.get(user.user_id)
    assert after is not None and after.username == "Pat"


def test_a_rename_updates_the_key_the_username_is_found_by(user_service: UserService) -> None:
    user = user_service.create(UserCreateRequest(username="Old", password="TestPassword123"))

    user_service.update(user.user_id, UserUpdateRequest(username="New"))

    assert user_service.get_by_username("old") is None
    found = user_service.get_by_username("NEW")
    assert found is not None and found.user_id == user.user_id
    # The freed name can be taken by another account.
    assert user_service.create(UserCreateRequest(username="old", password="TestPassword123")).username == "old"
