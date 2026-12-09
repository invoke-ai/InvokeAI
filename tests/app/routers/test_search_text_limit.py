"""A search text is bounded: SQLite refuses a LIKE/GLOB pattern of more than 50,000 bytes, so an unbounded text of
letters beyond ASCII would be a 500 instead of a refusal. The limit holds for every route that takes a search text, or a
prefix of a key or an origin, whatever its method. Tags are not bounded (they are not when written, and the library
asks for the counts of all of them in one request); the query layer answers for a tag too long for a pattern."""

from fastapi import status
from fastapi.testclient import TestClient

from invokeai.app.api.routers._limits import MAX_SEARCH_TEXT_LENGTH
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invoker import Invoker

# The widest class of `fold_case` is 10 bytes for a letter, and the first letter is written once per member.
WORST_TEXT = "é" + "k" * (MAX_SEARCH_TEXT_LENGTH - 1)
TOO_LONG = "é" + "k" * MAX_SEARCH_TEXT_LENGTH
PATH_VALUES = {"date": "2026-01-01", "queue_id": "default", "board_id": "none", "video_id": "none"}
SEARCH_PARAMETERS = {"search_term", "query", "prefix", "origin_prefix"}


def _search_routes(client: TestClient) -> list[tuple[str, str]]:
    """(path, parameter) of every GET route of the API that takes a text matched in the database."""
    routes = []
    for path, operations in client.app.openapi()["paths"].items():  # type: ignore[union-attr]
        for parameter in operations.get("get", {}).get("parameters", []):
            if parameter["in"] == "query" and parameter["name"] in SEARCH_PARAMETERS:
                routes.append((path, parameter["name"]))
    return routes


def _url(path: str) -> str:
    for name, value in PATH_VALUES.items():
        path = path.replace("{" + name + "}", value)
    return path


def test_every_route_that_matches_a_search_text_is_covered(client: TestClient) -> None:
    # The list below is read from the API itself, so a new search parameter is tested without being named here.
    paths = {path for path, _ in _search_routes(client)}

    assert {"/api/v1/images/", "/api/v1/gallery/item_names", "/api/v1/workflows/", "/api/v1/videos/"} <= paths


def test_a_search_text_over_the_limit_is_refused(client: TestClient, user1_token: str) -> None:
    headers = {"Authorization": f"Bearer {user1_token}"}
    outcomes = {}

    for path, parameter in _search_routes(client):
        # A prefix names a key, which holds at most 255 characters.
        value = TOO_LONG[:256] if parameter == "prefix" else TOO_LONG
        outcomes[f"{path} {parameter}"] = client.get(_url(path), params={parameter: value}, headers=headers).status_code

    assert [route for route, code in outcomes.items() if code != status.HTTP_422_UNPROCESSABLE_ENTITY] == []


def test_a_search_text_at_the_limit_is_searched_on_sqlite(
    client: TestClient, user1_token: str, mock_invoker: Invoker
) -> None:
    # The pattern of the longest allowed text stays under SQLite's 50,000 bytes, where the pattern of a longer one
    # raised "LIKE or GLOB pattern too complex" and the route answered 500.
    user1 = mock_invoker.services.users.get_by_email("user1@test.com")
    assert user1 is not None
    mock_invoker.services.image_records.save(
        image_name="img.png",
        image_origin=ResourceOrigin.INTERNAL,
        image_category=ImageCategory.GENERAL,
        width=10,
        height=10,
        has_workflow=False,
        user_id=user1.user_id,
    )

    response = client.get(
        "/api/v1/gallery/item_names",
        params={"search_term": WORST_TEXT},
        headers={"Authorization": f"Bearer {user1_token}"},
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["item_names"] == []
