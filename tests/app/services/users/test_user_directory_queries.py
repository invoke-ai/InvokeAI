"""The user directory's queries on every database backend: who they may name, matched and ordered how."""

from typing import Optional

import pytest
from sqlalchemy import insert

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.users import users

CALLER = "caller"


@pytest.fixture
def database_with_accounts(database: Database) -> Database:
    accounts: list[tuple[str, str, Optional[str], bool]] = [
        (CALLER, "caller@test.com", "Caller Smith", True),
        ("b-zed", "zed@test.com", "zed smith", True),
        ("a-amy", "amy.smith@test.com", None, True),
        ("c-ann", "ann@test.com", "Ann SMITH", True),
        ("d-gone", "gone@test.com", "Gone Smith", False),
        ("e-pct", "pct@test.com", "100% Sure", True),
        ("f-num", "num@test.com", "1000 Sure", True),
        ("g-und", "und@test.com", "a_b", True),
        ("h-axb", "axb@test.com", "axb", True),
    ]
    with database.begin(write=True) as conn:
        conn.execute(
            insert(users),
            [
                {"user_id": u, "email": e, "display_name": n, "is_active": a, "password_hash": "-"}
                for u, e, n, a in accounts
            ],
        )
    return database


def _search(database: Database, text: str, limit: int = 10) -> list[str]:
    return [user.user_id for user in database.queries.users.search(text, caller_id=CALLER, limit=limit)]


def test_search_folds_case_over_names_and_emails_and_orders_by_name_then_email(
    database_with_accounts: Database,
) -> None:
    # Amy has no name, so her email orders her; the caller and the deactivated account are left out.
    assert _search(database_with_accounts, "SMITH") == ["a-amy", "c-ann", "b-zed"]
    assert _search(database_with_accounts, "smith", limit=2) == ["a-amy", "c-ann"]


def test_search_takes_wildcards_literally(database_with_accounts: Database) -> None:
    assert _search(database_with_accounts, "0%") == ["e-pct"]
    assert _search(database_with_accounts, "a_") == ["g-und"]


def test_search_never_names_the_system_account(database_with_accounts: Database) -> None:
    assert _search(database_with_accounts, "system") == []


def test_find_by_email_folds_case_and_names_only_another_active_account(database_with_accounts: Database) -> None:
    def find(email: str) -> Optional[str]:
        found = database_with_accounts.queries.users.find_by_email(email, caller_id=CALLER)
        return found.user_id if found is not None else None

    assert find("ANN@Test.com") == "c-ann"
    assert [find(email) for email in ("caller@test.com", "gone@test.com", "ann@test", "%@test.com")] == [None] * 4
