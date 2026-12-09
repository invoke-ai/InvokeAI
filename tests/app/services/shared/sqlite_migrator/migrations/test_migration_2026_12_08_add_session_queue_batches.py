"""Existing batches get their record, and finished items the results they delivered, once however often it runs."""

import itertools
import json
from pathlib import Path
from typing import Any

from sqlalchemy import delete, insert, select

from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.images import images
from invokeai.app.services.shared.database.schema.migrator import applied_migrations
from invokeai.app.services.shared.database.schema.session_queue import session_queue, session_queue_batches
from tests.fixtures.database import migrate_to_newest

MIGRATION_ID = "2026_12_08_add_session_queue_batches"
CREATED_AT = "2026-01-01 00:00:00.000"
_SESSION_IDS = itertools.count()


def _session(results: dict[str, str], edges: tuple[tuple[str, str], ...] = ()) -> str:
    """A stored session whose nodes each output an image, with edges between them."""
    return json.dumps(
        {
            "graph": {
                "nodes": {},
                "edges": [
                    {"source": {"node_id": a, "field": "image"}, "destination": {"node_id": b, "field": "image"}}
                    for a, b in edges
                ],
            },
            "results": {
                node: {"type": "image_output", "image": {"image_name": name}} for node, name in results.items()
            },
        }
    )


def _insert(database: Database, batch_id: str, status: str, *, user_id: str = "owner", **values: Any) -> int:
    row = {
        "queue_id": "default",
        "batch_id": batch_id,
        "session_id": f"session-{next(_SESSION_IDS)}",
        "session": _session({}),
        "status": status,
        "user_id": user_id,
        "created_at": CREATED_AT,
        "updated_at": CREATED_AT,
        **values,
    }
    with database.begin(write=True) as conn:
        return conn.execute(session_queue.insert().values(row)).inserted_primary_key[0]


def _migrate_again(database: Database, root: Path) -> None:
    with database.begin(write=True) as conn:
        conn.execute(delete(applied_migrations).where(applied_migrations.c.migration_id == MIGRATION_ID))
    migrate_to_newest(database, root)


def test_backfills_each_batch_once_and_the_results_finished_items_delivered(database: Database, tmp_path: Path) -> None:
    with database.begin(write=True) as conn:
        conn.execute(
            insert(images),
            [
                {"image_name": name, "image_origin": "internal", "image_category": category, "width": 1, "height": 1}
                | {"is_intermediate": intermediate}
                for name, category, intermediate in [
                    ("saved.png", "general", False),
                    ("mask.png", "mask", False),
                    ("staged.png", "general", True),
                    ("resized.png", "general", True),
                ]
            ],
        )
    saved = _insert(
        database,
        "old",
        "completed",
        session=_session({"save": "saved.png", "copy": "saved.png", "mask": "mask.png"}),
        origin="canvas",
        workflow=json.dumps({"name": "My workflow"}),
        field_values='[{"node_path": "n", "field_name": "f", "value": 1}]',
    )
    # Staged onto the canvas: intermediates only, of which the graph's output is the result.
    staged = _insert(
        database,
        "old",
        "completed",
        session=_session({"resize": "resized.png", "canvas_output": "staged.png"}, (("resize", "canvas_output"),)),
    )
    child = _insert(database, "old", "completed", session=_session({"child": "saved.png"}), parent_item_id=saved)
    waiting = _insert(database, "new", "pending", session=_session({"early": "saved.png"}))
    # Before batch ids were unique per queue, another account's batch could share one.
    theirs = _insert(database, "old", "completed", user_id="other", origin="theirs")

    _migrate_again(database, tmp_path)
    _migrate_again(database, tmp_path)

    b = session_queue_batches.c
    with database.begin(write=False) as conn:
        records = conn.execute(
            select(b.batch_id, b.user_id, b.origin, b.created_at, b.runs, b.workflow_name).order_by(b.batch_id)
        ).all()
        refs = dict(conn.execute(select(session_queue.c.item_id, session_queue.c.result_refs)).all())
    assert [tuple(row) for row in records] == [
        ("new", "owner", None, CREATED_AT, 1, None),
        ("old", "owner", "canvas", CREATED_AT, 1, "My workflow"),
    ]
    assert refs == {
        saved: '[{"kind":"image","name":"saved.png"}]',
        staged: '[{"kind":"image","name":"staged.png"}]',
        child: '[{"kind":"image","name":"saved.png"}]',
        waiting: None,
        theirs: "[]",
    }

    history = SessionQueue(database).list_batches("default", "history", caller_id="owner", owner_id=None)
    batches = {batch.user_id: batch for batch in history.items}
    assert (batches["owner"].workflow_name, batches["owner"].counts.completed) == ("My workflow", 2)
    assert batches["owner"].result_preview.total == 2
    # The other account's batch shows its own origin and none of the owner's facts.
    assert (batches["other"].origin, batches["other"].workflow_name, batches["other"].sample_field_values) == (
        "theirs",
        None,
        None,
    )
