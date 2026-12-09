"""A search text is bounded (`MAX_SEARCH_TEXT_LENGTH`, with the reason in `LikePattern`), so a too long one is a 422 and
not a 500. The bound holds for every route that takes a search text, or a prefix of a key or an origin, of every method
(the routes are read from the API's OpenAPI document). Workflow tags are not bounded: the query layer answers for them."""

from fastapi import status
from fastapi.testclient import TestClient

from invokeai.app.api.routers._limits import MAX_SEARCH_TEXT_LENGTH
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invoker import Invoker

# The widest class of `fold_case` is 10 bytes for a letter: a cased letter beyond the BMP, `[𐐨𐐀]`.
WORST_TEXT = "𐐨" * MAX_SEARCH_TEXT_LENGTH
TOO_LONG = "𐐨" * (MAX_SEARCH_TEXT_LENGTH + 1)
PATH_VALUES = {"date": "2026-01-01", "queue_id": "default", "board_id": "none", "video_id": "none"}
SEARCH_PARAMETERS = {"search_term", "query", "prefix", "origin_prefix"}


def _search_routes(client: TestClient) -> list[tuple[str, str, str]]:
    """(method, path, parameter) of every route of the API, of any method, that takes a text matched in the database."""
    routes = []
    for path, operations in client.app.openapi()["paths"].items():  # type: ignore[union-attr]
        for method, operation in operations.items():
            for parameter in operation.get("parameters", []):
                if parameter["in"] == "query" and parameter["name"] in SEARCH_PARAMETERS:
                    routes.append((method, path, parameter["name"]))
    return routes


def _url(path: str) -> str:
    for name, value in PATH_VALUES.items():
        path = path.replace("{" + name + "}", value)
    return path


def test_every_route_that_matches_a_search_text_is_covered(client: TestClient) -> None:
    # The list below is read from the API itself, so a new search parameter is tested without being named here.
    routes = {(method, path) for method, path, _ in _search_routes(client)}

    assert {
        ("get", "/api/v1/images/"),
        ("get", "/api/v1/gallery/item_names"),
        ("get", "/api/v1/workflows/"),
        ("get", "/api/v1/videos/"),
        ("get", "/api/v1/queue/{queue_id}/item_ids"),
        ("put", "/api/v1/queue/{queue_id}/cancel_all_except_current"),
        ("put", "/api/v1/queue/{queue_id}/cancel_all"),
    } <= routes


def test_the_tags_of_a_workflow_filter_are_not_bounded(client: TestClient) -> None:
    paths = client.app.openapi()["paths"]  # type: ignore[union-attr]

    for path in ("/api/v1/workflows/", "/api/v1/workflows/counts_by_tag"):
        tags = next(parameter for parameter in paths[path]["get"]["parameters"] if parameter["name"] == "tags")
        assert "maxLength" not in str(tags["schema"])


def test_a_search_text_over_the_limit_is_refused(client: TestClient, user1_token: str) -> None:
    headers = {"Authorization": f"Bearer {user1_token}"}
    unbounded = []
    for method, path, parameter in _search_routes(client):
        # A prefix names a key or an origin, at most 255 characters.
        value = "k" * 256 if parameter.endswith("prefix") else TOO_LONG
        response = client.request(method, _url(path), params={parameter: value}, headers=headers)
        # The error itself: a route can answer 422 for another reason (a required parameter that is missing).
        detail = (
            response.json().get("detail", []) if response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY else []
        )
        if not any(error["loc"] == ["query", parameter] and error["type"] == "string_too_long" for error in detail):
            unbounded.append(f"{method} {path} {parameter}")

    assert unbounded == []


def test_a_search_text_at_the_limit_is_searched_on_sqlite(
    client: TestClient, user1_token: str, mock_invoker: Invoker
) -> None:
    # The longest allowed text of the widest classes still builds a pattern SQLite accepts (it raised "LIKE or GLOB
    # pattern too complex", an HTTP 500, past 50,000 bytes).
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
