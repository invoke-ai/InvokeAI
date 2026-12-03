import pytest

from invokeai.app.services.board_records.board_records_common import (
    BoardRecordNotFoundException,
    BoardRecordOrderBy,
)
from invokeai.app.services.board_records.board_records_default import BoardRecordStorage
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.shared.pagination import SQLiteDirection
from invokeai.backend.util.logging import InvokeAILogger
from tests.fixtures.board_actors import AS_ADMIN
from tests.fixtures.sqlite_database import create_mock_sqlite_database


def _create_board_storage() -> BoardRecordStorage:
    config = InvokeAIAppConfig(use_memory_db=True)
    db = create_mock_sqlite_database(config=config, logger=InvokeAILogger.get_logger())
    return BoardRecordStorage(db)


def test_sql_injection_payload_in_board_name_is_stored_as_plain_text() -> None:
    storage = _create_board_storage()

    payload = "name'); DROP TABLE boards; --"
    injected_board = storage.save(payload, "0")

    fetched = storage.get(injected_board.board_id)
    assert fetched.board_name == payload

    another_board = storage.save("safe board", "0")
    assert storage.get(another_board.board_id).board_name == "safe board"


def test_sql_injection_payload_in_board_id_does_not_bypass_where_clause() -> None:
    storage = _create_board_storage()

    storage.save("first board", "0")
    storage.save("second board", "0")

    payload = "does-not-exist' OR '1'='1"

    with pytest.raises(BoardRecordNotFoundException):
        storage.get(payload)


def test_sql_injection_payload_in_delete_does_not_delete_other_rows() -> None:
    storage = _create_board_storage()

    first = storage.save("first board", "0")
    second = storage.save("second board", "0")

    payload = f"{first.board_id}' OR '1'='1"
    # `delete_if_unclaimed` is the only deletion there is; the unconditional `delete` beside it had
    # no callers and bypassed the project guard, so it went.
    assert storage.delete_if_unclaimed(payload, AS_ADMIN) is False

    remaining = storage.get_many(
        order_by=BoardRecordOrderBy.CreatedAt,
        direction=SQLiteDirection.Ascending,
        limit=10,
        offset=0,
        include_archived=True,
        user_id="0",
        is_admin=True,
    )

    assert {board.board_id for board in remaining.items} == {first.board_id, second.board_id}
