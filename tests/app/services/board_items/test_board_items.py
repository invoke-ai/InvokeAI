"""Putting images and videos on boards and taking them off, over a real database with the real access rules."""

from collections.abc import Callable
from typing import Any, Optional

import pytest
from sqlalchemy import insert, update

from invokeai.app.services.board_access.board_access_common import (
    BoardAccessDeniedError,
    BoardAction,
    BoardRole,
    BoardViewer,
    GeneralAccess,
    ItemAccessDeniedError,
)
from invokeai.app.services.board_access.board_access_default import BoardAccessService
from invokeai.app.services.board_items.board_items_default import BoardItemsOutcome, BoardItemsService
from invokeai.app.services.board_records.board_records_common import BoardChanges, BoardRecordNotFoundException
from invokeai.app.services.board_records.board_records_default import BoardRecordStorage
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.image_records.image_records_default import ImageRecordStorage
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import ConflictError
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.shared.database.queries.board_images import BoardImageQueries
from invokeai.app.services.shared.database.queries.board_videos import BoardVideoQueries
from invokeai.app.services.shared.database.queries.boards import BoardQueries
from invokeai.app.services.shared.database.queries.images import ImageQueries
from invokeai.app.services.shared.database.queries.videos import VideoQueries
from invokeai.app.services.shared.database.schema.boards import board_members, boards
from invokeai.app.services.shared.database.schema.users import users
from invokeai.app.services.shared.media_references import MediaKind
from invokeai.app.services.video_records.video_records_default import VideoRecordStorage
from tests.fixtures.races import after_the_first_unit, when_called, while_in_flight

# Alice owns the item. Bob owns the board it starts on; Alice owns the other one. The rest hold the role in their
# name on Bob's board.
ALICE = BoardViewer("alice", is_admin=False)
BOB = BoardViewer("bob", is_admin=False)
EDITOR = BoardViewer("editor", is_admin=False)
CONTRIBUTOR = BoardViewer("contributor", is_admin=False)
VIEWER = BoardViewer("viewer", is_admin=False)
STRANGER = BoardViewer("stranger", is_admin=False)
ADMIN = BoardViewer("admin", is_admin=True)


class Gallery:
    """One media kind's records and boards, set up and read back outside the service under test."""

    def __init__(self, database: Database, kind: MediaKind) -> None:
        self.database = database
        self.kind: MediaKind = kind
        self.service = BoardItemsService(database, BoardAccessService(database))
        self.boards = BoardRecordStorage(database)
        with database.begin(write=True) as conn:
            conn.execute(
                insert(users),
                [
                    {"user_id": viewer.user_id, "email": f"{viewer.user_id}@test.com", "password_hash": "-"}
                    for viewer in (ALICE, BOB, EDITOR, CONTRIBUTOR, VIEWER, STRANGER, ADMIN)
                ],
            )
        self.source = self.boards.save("Source", BOB.user_id).board_id
        self.other = self.boards.save("Other", ALICE.user_id).board_id
        for viewer, role in ((EDITOR, "editor"), (CONTRIBUTOR, "contributor"), (VIEWER, "viewer")):
            self.grant(viewer, role)

    def grant(self, viewer: BoardViewer, role: BoardRole | str) -> None:
        with self.database.begin(write=True) as conn:
            conn.execute(
                insert(board_members).values(board_id=self.source, user_id=viewer.user_id, role=BoardRole(role).value)
            )

    def item(self, name: str, board_id: Optional[str] = None, owner: BoardViewer = ALICE) -> str:
        if self.kind == "image":
            ImageRecordStorage(self.database).save(
                image_name=name,
                image_origin=ResourceOrigin.INTERNAL,
                image_category=ImageCategory.GENERAL,
                width=8,
                height=8,
                has_workflow=False,
                user_id=owner.user_id,
            )
        else:
            VideoRecordStorage(self.database).save(
                video_name=name,
                video_origin=ResourceOrigin.INTERNAL,
                video_category=ImageCategory.GENERAL,
                width=8,
                height=8,
                duration=1.0,
                fps=8.0,
                has_workflow=False,
                is_intermediate=False,
                user_id=owner.user_id,
            )
        if board_id is not None:
            self.memberships(self.database.queries).add(board_id, name)
        return name

    def items(self, q: Queries) -> ImageQueries | VideoQueries:
        return q.images if self.kind == "image" else q.videos

    def memberships(self, q: Queries) -> BoardImageQueries | BoardVideoQueries:
        return q.board_images if self.kind == "image" else q.board_videos

    def board_of(self, name: str) -> Optional[str]:
        return self.memberships(self.database.queries).board_of(name)

    def delete(self, name: str) -> None:
        self.items(self.database.queries).delete(name)

    def add(self, names: list[str], board_id: str, viewer: BoardViewer, **kwargs: Any) -> BoardItemsOutcome:
        return self.service.add(self.kind, names, board_id, viewer, **kwargs)

    def remove(self, names: list[str], viewer: BoardViewer, **kwargs: Any) -> BoardItemsOutcome:
        return self.service.remove(self.kind, names, viewer, **kwargs)

    @property
    def membership_queries(self) -> type[BoardImageQueries] | type[BoardVideoQueries]:
        return BoardImageQueries if self.kind == "image" else BoardVideoQueries


@pytest.fixture(params=["image", "video"])
def gallery(request: pytest.FixtureRequest, database: Database) -> Gallery:
    return Gallery(database, request.param)


def _refusals(outcome: BoardItemsOutcome) -> dict[str, tuple[type[Exception], Optional[str]]]:
    """Each refused name's reason, with the action a board refused."""
    return {
        name: (type(error), error.action.value if isinstance(error, BoardAccessDeniedError) else None)
        for name, error in outcome.refused.items()
    }


ITEM_REFUSED = (ItemAccessDeniedError, None)
UNREADABLE = (BoardAccessDeniedError, BoardAction.Read.value)
NOT_ADDABLE = (BoardAccessDeniedError, BoardAction.AddMedia.value)


@pytest.mark.parametrize(
    ("viewer", "allowed"),
    [
        (ALICE, True),
        (ADMIN, True),
        (BOB, True),
        (EDITOR, True),
        (CONTRIBUTOR, False),
        (VIEWER, False),
        (STRANGER, False),
    ],
    ids=lambda value: value.user_id if isinstance(value, BoardViewer) else "",
)
def test_who_may_take_an_item_off_a_board(gallery: Gallery, viewer: BoardViewer, allowed: bool) -> None:
    name = gallery.item("item", gallery.source)

    outcome = gallery.remove([name], viewer)

    assert outcome.failed == {}
    if allowed:
        assert (outcome.done, outcome.affected_boards) == ([name], ["none", gallery.source])
        assert gallery.board_of(name) is None
    else:
        assert (outcome.done, outcome.affected_boards) == ([], [])
        assert _refusals(outcome) == {name: ITEM_REFUSED}
        assert gallery.board_of(name) == gallery.source


@pytest.mark.parametrize(
    ("viewer", "owner", "refusal"),
    [
        (CONTRIBUTOR, CONTRIBUTOR, None),
        (EDITOR, EDITOR, None),
        (BOB, BOB, None),
        (ADMIN, ALICE, None),
        (VIEWER, VIEWER, NOT_ADDABLE),
        (STRANGER, STRANGER, UNREADABLE),
        # Managing the board gives no right to put someone else's item on it.
        (BOB, ALICE, ITEM_REFUSED),
        (EDITOR, ALICE, ITEM_REFUSED),
    ],
    ids=lambda value: value.user_id if isinstance(value, BoardViewer) else "",
)
def test_who_may_put_an_item_on_a_board(
    gallery: Gallery, viewer: BoardViewer, owner: BoardViewer, refusal: Optional[tuple[type[Exception], str]]
) -> None:
    name = gallery.item("item", gallery.other, owner=owner)

    outcome = gallery.add([name], gallery.source, viewer)

    assert outcome.failed == {}
    if refusal is None:
        assert (outcome.done, outcome.affected_boards) == ([name], [gallery.source, gallery.other])
        assert gallery.board_of(name) == gallery.source
    else:
        assert (outcome.done, outcome.affected_boards) == ([], [])
        assert _refusals(outcome) == {name: refusal}
        assert gallery.board_of(name) == gallery.other


@pytest.mark.parametrize("viewer", [BOB, EDITOR], ids=["board owner", "editor"])
def test_managing_the_board_an_item_is_on_gives_no_right_to_move_it_away(gallery: Gallery, viewer: BoardViewer) -> None:
    name = gallery.item("item", gallery.source)
    # Both may add to the destination; neither manages it.
    gallery.boards.update(gallery.other, BoardChanges(general_access=GeneralAccess.Contributor))

    outcome = gallery.add([name], gallery.other, viewer)

    assert _refusals(outcome) == {name: ITEM_REFUSED}
    assert gallery.board_of(name) == gallery.source


def test_an_item_added_from_no_board_affects_the_uncategorized(gallery: Gallery) -> None:
    name = gallery.item("item")

    outcome = gallery.add([name], gallery.other, ALICE)

    assert (outcome.done, outcome.affected_boards) == ([name], [gallery.other, "none"])


@pytest.mark.parametrize("viewer", [ADMIN, STRANGER], ids=["admin", "stranger"])
def test_a_missing_board_is_refused_to_everyone(gallery: Gallery, viewer: BoardViewer) -> None:
    name = gallery.item("item", owner=viewer)

    outcome = gallery.add([name], "no-such-board", viewer)

    assert outcome.failed == {}
    assert _refusals(outcome) == {name: (BoardRecordNotFoundException, None)}


def test_adding_an_item_to_the_board_it_is_on_affects_that_board_once(gallery: Gallery) -> None:
    name = gallery.item("item", gallery.other)

    outcome = gallery.add([name], gallery.other, ALICE)

    assert (outcome.done, outcome.affected_boards) == ([name], [gallery.other])


def test_a_missing_item_has_vanished_from_a_removal(gallery: Gallery) -> None:
    outcome = gallery.remove(["gone"], STRANGER)

    assert (outcome.vanished, outcome.done, outcome.affected_boards) == (["gone"], [], [])
    assert outcome.refused == {} and outcome.failed == {}


def test_only_an_admin_learns_that_an_item_to_add_is_missing(gallery: Gallery) -> None:
    assert gallery.add(["gone"], gallery.other, ADMIN).vanished == ["gone"]

    outcome = gallery.add(["gone"], gallery.other, ALICE)

    assert (outcome.vanished, _refusals(outcome)) == ([], {"gone": ITEM_REFUSED})


@pytest.mark.parametrize("viewer", [ALICE, ADMIN], ids=["owner", "admin"])
def test_an_item_on_no_board_is_already_off(gallery: Gallery, viewer: BoardViewer) -> None:
    name = gallery.item("item")

    outcome = gallery.remove([name], viewer)

    assert (outcome.done, outcome.affected_boards) == ([name], ["none"])


def test_a_stranger_is_told_an_uncategorized_image_is_off_but_not_a_video(gallery: Gallery) -> None:
    name = gallery.item("item")

    outcome = gallery.remove([name], STRANGER)

    if gallery.kind == "image":
        assert (outcome.done, outcome.affected_boards) == ([name], ["none"])
    else:
        assert (outcome.done, _refusals(outcome)) == ([], {name: ITEM_REFUSED})


def test_a_batch_sorts_each_distinct_name_once_in_request_order(gallery: Gallery) -> None:
    mine = gallery.item("mine", gallery.other)
    loose = gallery.item("loose")
    foreign = gallery.item("foreign", gallery.source, owner=BOB)
    last = gallery.item("last", gallery.source)

    outcome = gallery.remove([mine, "gone", foreign, last, mine, loose, "gone", foreign], ALICE)

    assert outcome.done == [mine, last, loose]
    assert outcome.vanished == ["gone"]
    assert list(outcome.refused) == [foreign]
    assert outcome.failed == {}
    assert outcome.affected_boards == ["none", gallery.other, gallery.source]
    assert gallery.board_of(foreign) == gallery.source


@pytest.mark.parametrize("change", ["add", "remove"])
def test_check_only_reports_the_refusals_and_writes_nothing(gallery: Gallery, change: str) -> None:
    mine = gallery.item("mine", gallery.other)
    foreign = gallery.item("foreign", gallery.source, owner=BOB)

    if change == "add":
        outcome = gallery.add([mine, foreign], gallery.source, CONTRIBUTOR, check_only=True)
        assert list(outcome.refused) == [mine, foreign]
        outcome = gallery.add([mine, foreign], gallery.source, ADMIN, check_only=True)
        assert outcome.done == [mine, foreign]
    else:
        outcome = gallery.remove([mine, foreign], ALICE, check_only=True)
        assert (outcome.done, list(outcome.refused)) == ([mine], [foreign])

    assert gallery.board_of(mine) == gallery.other
    assert gallery.board_of(foreign) == gallery.source


@pytest.mark.parametrize("change", ["add", "remove"])
def test_a_write_that_fails_leaves_that_name_failed_and_the_rest_done(
    monkeypatch: pytest.MonkeyPatch, gallery: Gallery, change: str
) -> None:
    broken = gallery.item("broken", gallery.source)
    fine = gallery.item("fine", gallery.source)
    error = RuntimeError("disk I/O error")
    write = getattr(gallery.membership_queries, change)

    def failing(self: Any, first: str, second: str) -> Any:
        if broken in (first, second):
            raise error
        return write(self, first, second)

    monkeypatch.setattr(gallery.membership_queries, change, failing)

    if change == "add":
        outcome = gallery.add([broken, fine], gallery.other, ALICE)
    else:
        outcome = gallery.remove([broken, fine], ALICE)

    assert outcome.done == [fine]
    assert outcome.failed == {broken: error}
    assert gallery.board_of(broken) == gallery.source


def test_a_decision_that_cannot_be_taken_is_a_failure_not_a_refusal(
    monkeypatch: pytest.MonkeyPatch, gallery: Gallery
) -> None:
    name = gallery.item("item", gallery.source)
    error = RuntimeError("database is unreadable")

    def fail(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(BoardAccessService, "get", fail)

    outcome = gallery.remove([name], BOB)

    assert (outcome.done, outcome.refused, outcome.failed) == ([], {}, {name: error})
    assert gallery.board_of(name) == gallery.source


def test_a_name_that_loses_a_race_is_tried_again(monkeypatch: pytest.MonkeyPatch, gallery: Gallery) -> None:
    name = gallery.item("item", gallery.source)
    remove = gallery.membership_queries.remove
    attempts: list[str] = []

    def lose_once(self: Any, item_name: str, board_id: str) -> Any:
        attempts.append(item_name)
        if len(attempts) == 1:
            raise ConflictError("deadlock")
        return remove(self, item_name, board_id)

    monkeypatch.setattr(gallery.membership_queries, "remove", lose_once)

    outcome = gallery.remove([name], ALICE)

    assert (outcome.done, outcome.failed, len(attempts)) == ([name], {}, 2)
    assert gallery.board_of(name) is None


@pytest.mark.parametrize("change", ["moved", "uncategorized", "deleted"])
def test_a_concurrent_change_of_the_item_waits_for_its_removal(
    monkeypatch: pytest.MonkeyPatch, gallery: Gallery, change: str
) -> None:
    name = gallery.item("item", gallery.source)

    changes: dict[str, tuple[Callable[[], object], Optional[str]]] = {
        "moved": (lambda: gallery.add([name], gallery.other, ADMIN), gallery.other),
        "uncategorized": (lambda: gallery.remove([name], ADMIN), None),
        "deleted": (lambda: gallery.delete(name), None),
    }
    run_change, board_afterwards = changes[change]
    ended = when_called(monkeypatch, BoardAccessService, "require_item", run_change)

    outcome = gallery.remove([name], BOB)

    assert outcome.failed == {}
    assert (outcome.done, outcome.affected_boards) == ([name], ["none", gallery.source])
    assert ended() == []
    assert gallery.board_of(name) == board_afterwards


def test_a_board_changing_hands_waits_for_a_removal_its_owner_was_allowed(
    monkeypatch: pytest.MonkeyPatch, gallery: Gallery
) -> None:
    name = gallery.item("item", gallery.source)

    def hand_over() -> None:
        with gallery.database.begin(write=True) as conn:
            conn.execute(update(boards).where(boards.c.board_id == gallery.source).values(user_id=STRANGER.user_id))

    ended = when_called(monkeypatch, BoardAccessService, "require_item", hand_over)

    outcome = gallery.remove([name], BOB)

    assert outcome.failed == {}
    assert outcome.done == [name]
    assert ended() == []


@pytest.mark.parametrize("change", ["access revoked", "board deleted"])
def test_a_concurrent_change_of_the_destination_waits_for_the_addition(
    monkeypatch: pytest.MonkeyPatch, gallery: Gallery, change: str
) -> None:
    name = gallery.item("item", owner=STRANGER)
    gallery.boards.update(gallery.source, BoardChanges(general_access=GeneralAccess.Contributor))
    changes: dict[str, Callable[[], object]] = {
        "access revoked": lambda: gallery.boards.update(
            gallery.source, BoardChanges(general_access=GeneralAccess.Restricted)
        ),
        "board deleted": lambda: gallery.boards.delete_if_unclaimed(gallery.source),
    }
    ended = when_called(monkeypatch, BoardAccessService, "require_item", changes[change])

    outcome = gallery.add([name], gallery.source, STRANGER)

    assert outcome.failed == {}
    assert outcome.done == [name]
    assert ended() == []
    # Deleting the board takes its items with it off, after the addition.
    assert gallery.board_of(name) == (None if change == "board deleted" else gallery.source)


def _during(
    gallery: Gallery, in_flight: Callable[[Queries], object], call: Callable[[], BoardItemsOutcome]
) -> BoardItemsOutcome:
    """The outcome of `call`, started while a transaction has done `in_flight` and has not committed."""
    outcomes: list[BoardItemsOutcome] = []
    assert while_in_flight(gallery.database, in_flight, lambda: outcomes.append(call())) == []
    assert outcomes[0].failed == {}
    return outcomes[0]


def test_an_addition_is_judged_by_access_as_it_is_once_the_board_is_locked(gallery: Gallery) -> None:
    name = gallery.item("item", owner=STRANGER)
    gallery.boards.update(gallery.source, BoardChanges(general_access=GeneralAccess.Contributor))

    outcome = _during(
        gallery,
        lambda q: q.boards.update(gallery.source, BoardChanges(general_access=GeneralAccess.Restricted)),
        lambda: gallery.add([name], gallery.source, STRANGER),
    )

    assert _refusals(outcome) == {name: UNREADABLE}
    assert gallery.board_of(name) is None


@pytest.mark.parametrize("change", ["moved", "board handed over"])
def test_a_removal_is_judged_by_the_board_as_it_is_once_it_is_locked(gallery: Gallery, change: str) -> None:
    name = gallery.item("item", gallery.source)

    def in_flight(q: Queries) -> None:
        if change == "moved":
            gallery.items(q).lock(name)
            gallery.memberships(q).add(gallery.other, name)
        else:
            q.users.transfer_work(BOB.user_id, STRANGER.user_id)

    outcome = _during(gallery, in_flight, lambda: gallery.remove([name], BOB))

    assert _refusals(outcome) == {name: ITEM_REFUSED}
    assert gallery.board_of(name) == (gallery.other if change == "moved" else gallery.source)


@pytest.mark.parametrize("change", ["moved", "uncategorized", "deleted"])
def test_an_addition_sees_the_item_as_it_is_once_it_is_locked(gallery: Gallery, change: str) -> None:
    name = gallery.item("item", gallery.source)
    destination = gallery.boards.save("Third", ALICE.user_id).board_id

    def in_flight(q: Queries) -> None:
        gallery.items(q).lock(name)
        if change == "moved":
            gallery.memberships(q).add(gallery.other, name)
        elif change == "uncategorized":
            gallery.memberships(q).remove(name, gallery.source)
        else:
            gallery.items(q).delete(name)

    outcome = _during(gallery, in_flight, lambda: gallery.add([name], destination, ADMIN))

    if change == "deleted":
        assert (outcome.done, outcome.vanished) == ([], [name])
    else:
        left = gallery.other if change == "moved" else "none"
        assert (outcome.done, outcome.affected_boards) == ([name], [destination, left])


def test_a_manager_removing_from_a_board_deleted_meanwhile_finds_the_item_on_none(gallery: Gallery) -> None:
    name = gallery.item("item", gallery.source)

    outcome = _during(
        gallery, lambda q: q.boards.delete_if_unclaimed(gallery.source), lambda: gallery.remove([name], BOB)
    )

    if gallery.kind == "image":
        assert (outcome.done, outcome.affected_boards) == ([name], ["none"])
    else:
        assert _refusals(outcome) == {name: ITEM_REFUSED}
    assert gallery.board_of(name) is None


@pytest.mark.parametrize("held", ["item", "board"])
def test_an_addition_and_an_account_transfer_lock_in_one_order(
    monkeypatch: pytest.MonkeyPatch, gallery: Gallery, lost_races: list[ConflictError], held: str
) -> None:
    """The transfer starts while the addition holds the item's lock, then while it holds the board's too."""
    name = gallery.item("item")
    # A membership of the new owner on a board they receive, which the transfer drops.
    with gallery.database.begin(write=True) as conn:
        conn.execute(insert(board_members).values(board_id=gallery.other, user_id=STRANGER.user_id, role="viewer"))
        # Enough boards of Alice's that MySQL reads them by their owner, whichever way the transfer selects them.
        conn.execute(
            insert(boards),
            [{"board_id": f"extra-{n}", "board_name": "-", "user_id": ALICE.user_id} for n in range(30)],
        )
    items = type(gallery.items(gallery.database.queries))

    def transfer() -> None:
        gallery.database.queries.run(lambda q: q.users.transfer_work(ALICE.user_id, STRANGER.user_id))

    ended = when_called(monkeypatch, items if held == "item" else BoardQueries, "lock", transfer)

    outcome = gallery.add([name], gallery.other, ADMIN)

    assert (outcome.done, outcome.failed) == ([name], {})
    assert ended() == []
    assert lost_races == []


@pytest.mark.parametrize("change", ["moved", "uncategorized", "deleted", "right revoked"])
def test_a_later_name_is_judged_as_it_is_by_then(
    monkeypatch: pytest.MonkeyPatch, gallery: Gallery, change: str
) -> None:
    first = gallery.item("first", gallery.source)
    # Bob's too, so that a report of the board `second` was on shows it was judged as it was before.
    spare = gallery.boards.save("Spare", BOB.user_id).board_id
    second = gallery.item("second", spare)

    def hand_over() -> None:
        with gallery.database.begin(write=True) as conn:
            conn.execute(update(boards).where(boards.c.board_id == spare).values(user_id=STRANGER.user_id))

    changes: dict[str, Callable[[], object]] = {
        "moved": lambda: gallery.add([second], gallery.other, ADMIN),
        "uncategorized": lambda: gallery.remove([second], ADMIN),
        "deleted": lambda: gallery.delete(second),
        "right revoked": hand_over,
    }
    after_the_first_unit(monkeypatch, gallery.database, changes[change])

    outcome = gallery.remove([first, second], BOB)

    assert outcome.failed == {}
    assert outcome.affected_boards == ["none", gallery.source]
    if change == "deleted":
        assert (outcome.done, outcome.vanished) == ([first], ["second"])
    elif change == "uncategorized" and gallery.kind == "image":
        assert outcome.done == [first, second]
    else:
        # Bob manages neither the board it moved to, a video on no board, nor the board he handed over.
        assert (outcome.done, _refusals(outcome)) == ([first], {second: ITEM_REFUSED})


def test_a_destination_revoked_mid_batch_refuses_the_remaining_names(
    monkeypatch: pytest.MonkeyPatch, gallery: Gallery
) -> None:
    gallery.boards.update(gallery.source, BoardChanges(general_access=GeneralAccess.Contributor))
    names = [gallery.item(name, owner=STRANGER) for name in ("first", "second", "third")]
    after_the_first_unit(
        monkeypatch,
        gallery.database,
        lambda: gallery.boards.update(gallery.source, BoardChanges(general_access=GeneralAccess.Restricted)),
    )

    outcome = gallery.add(names, gallery.source, STRANGER)

    assert outcome.done == ["first"]
    assert _refusals(outcome) == {"second": UNREADABLE, "third": UNREADABLE}
