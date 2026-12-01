"""Sharing a board with accounts and handing it to another, through the boards API, by role."""

from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api_app import app
from invokeai.app.services.auth.token_service import TokenData, create_access_token, set_jwt_secret
from invokeai.app.services.events.events_common import BoardAccessChangedEvent
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.projects import projects
from invokeai.app.services.users.users_common import UserCreateRequest, UserUpdateRequest

OWNER, ADMIN, EDITOR, VIEWER, OUTSIDER, TARGET = "owner", "admin", "editor", "viewer", "outsider", "target"


class MockApiDependencies(ApiDependencies):
    invoker: Invoker

    def __init__(self, invoker: Invoker) -> None:
        self.invoker = invoker


class Fixture:
    def __init__(self, invoker: Invoker, database: Database) -> None:
        self.invoker = invoker
        self.database = database
        self.client = TestClient(app)
        self.ids: dict[str, str] = {}
        for name in (OWNER, ADMIN, EDITOR, VIEWER, OUTSIDER, TARGET):
            user = invoker.services.users.create(
                UserCreateRequest(
                    email=f"{name}@test.com", display_name=name.title(), password="pw", is_admin=name == ADMIN
                ),
                strict_password_checking=False,
            )
            self.ids[name] = user.user_id
        self.board_id = invoker.services.board_records.save("Shared", self.ids[OWNER]).board_id
        self.put(OWNER, EDITOR, "editor")
        self.put(OWNER, VIEWER, "viewer")
        self.events.clear()

    @property
    def events(self) -> list[Any]:
        return self.invoker.services.events.events  # type: ignore[attr-defined]

    def access_events(self) -> list[BoardAccessChangedEvent]:
        return [event for event in self.events if isinstance(event, BoardAccessChangedEvent)]

    def headers(self, name: str) -> dict[str, str]:
        token = create_access_token(TokenData(user_id=self.ids[name], email=f"{name}@test.com", is_admin=name == ADMIN))
        return {"Authorization": f"Bearer {token}"}

    def get_members(self, caller: str, board_id: Optional[str] = None) -> Any:
        return self.client.get(f"/api/v1/boards/{board_id or self.board_id}/members", headers=self.headers(caller))

    def put(self, caller: str, target: str, role: str, board_id: Optional[str] = None) -> Any:
        user_id = self.ids.get(target, target)
        return self.client.put(
            f"/api/v1/boards/{board_id or self.board_id}/members/{user_id}",
            json={"role": role},
            headers=self.headers(caller),
        )

    def delete(self, caller: str, target: str, board_id: Optional[str] = None) -> Any:
        user_id = self.ids.get(target, target)
        return self.client.delete(
            f"/api/v1/boards/{board_id or self.board_id}/members/{user_id}", headers=self.headers(caller)
        )

    def transfer(self, caller: str, target: str, board_id: Optional[str] = None) -> Any:
        return self.client.post(
            f"/api/v1/boards/{board_id or self.board_id}/transfer",
            json={"user_id": self.ids.get(target, target)},
            headers=self.headers(caller),
        )

    def get_board(self, caller: str) -> Any:
        return self.client.get(f"/api/v1/boards/{self.board_id}", headers=self.headers(caller))

    def inbox(self) -> str:
        board_id = self.invoker.services.board_records.save("Project", self.ids[OWNER]).board_id
        with self.database.begin(write=True) as conn:
            conn.execute(
                insert(projects).values(project_id="p", user_id=self.ids[OWNER], name="P", data="{}", board_id=board_id)
            )
        return board_id


@pytest.fixture
def f(monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, mock_sqlite_database: Database) -> Fixture:
    set_jwt_secret("test-secret-key-for-unit-tests-only-do-not-use-in-production")
    mock_invoker.services.configuration.multiuser = True
    deps = MockApiDependencies(mock_invoker)
    for module in ("auth_dependencies", "routers.boards", "routers._access"):
        monkeypatch.setattr(f"invokeai.app.api.{module}.ApiDependencies", deps)
    return Fixture(mock_invoker, mock_sqlite_database)


def _code(response: Any) -> str:
    return response.json()["detail"]["code"]


def test_the_owner_shares_the_board_and_the_member_hears_of_it(f: Fixture) -> None:
    response = f.put(OWNER, TARGET, "contributor")

    assert response.status_code == 200
    body = response.json()
    assert body["user"] == {
        "user_id": f.ids[TARGET],
        "display_name": "Target",
        "email": "target@test.com",
        "is_active": True,
    }
    assert body["role"] == "contributor"
    assert body["granted_by"]["user_id"] == f.ids[OWNER]
    assert f.get_board(TARGET).json()["my_role"] == "contributor"
    assert [event.affected_user_ids for event in f.access_events()] == [(f.ids[TARGET],)]


def test_an_admin_changes_a_role_on_someone_elses_board_and_becomes_its_granter(f: Fixture) -> None:
    response = f.put(ADMIN, VIEWER, "editor")

    assert response.status_code == 200
    assert (response.json()["role"], response.json()["granted_by"]["user_id"]) == ("editor", f.ids[ADMIN])
    # Who granted a role is named, never emailed, even to the board's owner.
    granted = f.get_members(OWNER).json()["members"][1]["granted_by"]
    assert (granted["display_name"], granted["email"]) == ("Admin", None)


def test_an_editor_may_not_manage_members(f: Fixture) -> None:
    for response in (f.put(EDITOR, TARGET, "viewer"), f.delete(EDITOR, VIEWER)):
        assert (response.status_code, _code(response)) == (403, "board_action_denied")


def test_a_reader_sees_names_but_only_their_own_email(f: Fixture) -> None:
    response = f.get_members(VIEWER)

    assert response.status_code == 200
    body = response.json()
    assert (body["owner"]["display_name"], body["owner"]["email"]) == ("Owner", None)
    assert [(m["user"]["display_name"], m["user"]["email"], m["role"]) for m in body["members"]] == [
        ("Editor", None, "editor"),
        ("Viewer", "viewer@test.com", "viewer"),
    ]
    assert body["members"][0]["granted_by"] == {
        "user_id": f.ids[OWNER],
        "display_name": "Owner",
        "email": None,
        "is_active": True,
    }


@pytest.mark.parametrize("caller", [OWNER, ADMIN])
def test_those_who_manage_members_see_every_email(f: Fixture, caller: str) -> None:
    body = f.get_members(caller).json()

    assert body["owner"]["email"] == "owner@test.com"
    assert [m["user"]["email"] for m in body["members"]] == ["editor@test.com", "viewer@test.com"]


def test_a_caller_who_cannot_read_the_board_is_refused_as_unreadable(f: Fixture) -> None:
    for response in (
        f.get_members(OUTSIDER),
        f.put(OUTSIDER, TARGET, "viewer"),
        # Decided under the board's lock: removing someone else has no check before the storage's.
        f.delete(OUTSIDER, VIEWER),
        f.transfer(OUTSIDER, TARGET),
    ):
        assert (response.status_code, _code(response)) == (403, "board_unreadable")


def test_a_missing_board_is_not_found(f: Fixture) -> None:
    for response in (
        f.get_members(OWNER, board_id="missing"),
        f.put(OWNER, TARGET, "viewer", board_id="missing"),
        f.delete(OWNER, VIEWER, board_id="missing"),
        f.transfer(OWNER, TARGET, board_id="missing"),
    ):
        assert (response.status_code, response.json()["detail"]) == (404, "Board not found")


def test_a_projects_inbox_is_shared_with_no_one_and_cannot_be_handed_over(f: Fixture) -> None:
    inbox_id = f.inbox()

    for response in (f.put(OWNER, TARGET, "viewer", board_id=inbox_id), f.transfer(ADMIN, TARGET, board_id=inbox_id)):
        assert (response.status_code, _code(response)) == (409, "board_is_inbox")
    assert f.get_board(TARGET).status_code == 403


@pytest.mark.parametrize("route", ["put", "transfer"])
def test_the_owner_and_deactivated_or_unknown_accounts_cannot_be_targets(f: Fixture, route: str) -> None:
    def send(target: str) -> Any:
        return f.put(OWNER, target, "viewer") if route == "put" else f.transfer(OWNER, target)

    f.invoker.services.users.update(f.ids[TARGET], UserUpdateRequest(is_active=False))

    assert _code(send(OWNER)) == "member_is_owner"
    assert (send(TARGET).status_code, _code(send(TARGET))) == (409, "user_inactive")
    for unknown in ("nobody", "system"):
        response = send(unknown)
        assert (response.status_code, response.json()["detail"]) == (
            404,
            {"code": "user_not_found", "message": "User not found"},
        )
    assert f.access_events() == []


def test_the_owner_role_is_not_a_member_role(f: Fixture) -> None:
    assert f.put(OWNER, TARGET, "owner").status_code == 422


def test_leaving_is_harmless_to_repeat_once_the_board_is_unreadable(f: Fixture) -> None:
    assert f.delete(VIEWER, VIEWER).status_code == 204
    assert _code(f.get_board(VIEWER)) == "board_unreadable"

    assert f.delete(VIEWER, VIEWER).status_code == 204
    assert f.delete(OUTSIDER, OUTSIDER).status_code == 204
    assert [event.affected_user_ids for event in f.access_events()] == [(f.ids[VIEWER],)]


def test_removing_a_member_is_idempotent_and_announced_once(f: Fixture) -> None:
    assert f.delete(OWNER, EDITOR).status_code == 204
    assert f.delete(OWNER, EDITOR).status_code == 204

    assert [m["user"]["user_id"] for m in f.get_members(OWNER).json()["members"]] == [f.ids[VIEWER]]
    assert len(f.access_events()) == 1


def test_a_transfer_makes_the_target_owner_and_keeps_the_previous_owner_as_an_editor(f: Fixture) -> None:
    response = f.transfer(OWNER, VIEWER)

    assert response.status_code == 200
    assert (response.json()["user_id"], response.json()["my_role"]) == (f.ids[VIEWER], "editor")
    assert "transfer" not in response.json()["allowed_actions"]
    new_owner_view = f.get_board(VIEWER).json()
    assert new_owner_view["my_role"] == "owner"
    assert {"manage_members", "transfer"} <= set(new_owner_view["allowed_actions"])
    renamed = f.client.patch(f"/api/v1/boards/{f.board_id}", json={"board_name": "Renamed"}, headers=f.headers(OWNER))
    assert renamed.status_code == 201
    assert _code(f.put(OWNER, TARGET, "viewer")) == "board_action_denied"
    assert [set(event.affected_user_ids) for event in f.access_events()] == [{f.ids[OWNER], f.ids[VIEWER]}]


def test_an_editor_may_not_transfer_the_board(f: Fixture) -> None:
    assert _code(f.transfer(EDITOR, TARGET)) == "board_action_denied"


def test_a_general_access_change_is_announced_to_everyone(f: Fixture) -> None:
    response = f.client.patch(
        f"/api/v1/boards/{f.board_id}", json={"general_access": "viewer"}, headers=f.headers(OWNER)
    )

    assert response.status_code == 201
    assert [(event.board_id, event.everyone) for event in f.access_events()] == [(f.board_id, True)]


def test_setting_general_access_to_its_current_value_announces_nothing(f: Fixture) -> None:
    response = f.client.patch(
        f"/api/v1/boards/{f.board_id}", json={"general_access": "restricted"}, headers=f.headers(OWNER)
    )

    assert response.status_code == 201
    assert f.access_events() == []
