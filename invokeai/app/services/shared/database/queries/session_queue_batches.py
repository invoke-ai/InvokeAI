"""The queue read by batch: a page of a section's batches with their summaries, and a page of one batch's items.

A batch counts its root items, and of a retry family (an item and its retries) only the newest member, so that a
retried failure counts once and a workflow call's children count not at all. Its owner is its items' owner; its record
(`session_queue_batches`) adds what it was enqueued as when the record is that owner's. Pages are keysets: the page
after a position takes the order keys of the last row read (`after`).

A section page is chosen first, from the fewest rows that decide it: `now` and `next` group only the batches with an
open item, which the status index finds; `history` groups the queue's root items from the covering rollup index. The
page's batches are then summarised by the same index, each by its account and id.
"""

import functools
from collections.abc import Sequence
from typing import Any, Literal, NamedTuple, Optional

from sqlalchemy import (
    ColumnElement,
    Connection,
    Select,
    and_,
    bindparam,
    case,
    exists,
    func,
    insert,
    literal,
    not_,
    or_,
    select,
    update,
)

from invokeai.app.services.session_queue.result_refs import MediaRecord, ResultRef, name_chunks
from invokeai.app.services.shared.database.dialect import (
    CaseInsensitiveLike,
    OrderedJoin,
    SecondsBetween,
    Unindexed,
    fixed_limit,
    insert_ignore,
    like_prefix,
)
from invokeai.app.services.shared.database.queries.base import IN_CHUNK, QueryModule, read, write
from invokeai.app.services.shared.database.schema.images import images
from invokeai.app.services.shared.database.schema.session_queue import session_queue, session_queue_batches
from invokeai.app.services.shared.database.schema.users import users
from invokeai.app.services.shared.database.schema.videos import videos

Section = Literal["now", "next", "history"]
ItemGroup = Literal["open", "finished"]
STATUSES = ("pending", "in_progress", "waiting", "completed", "failed", "canceled")
PREVIEW_ITEMS = 6

_Q = session_queue.c
_B = session_queue_batches.c
_LATER = session_queue.alias("later")
_FIRST = session_queue.alias("first_item")
_Keys = Sequence[tuple[ColumnElement[Any], bool]]


def _is(*statuses: str) -> ColumnElement[bool]:
    return _Q.status.in_([literal(status) for status in statuses])


# Only failed and canceled items are retried, so only they can have a newer member to look up.
_NEWEST_RETRY = or_(
    _Q.status.not_in([literal("failed"), literal("canceled")]),
    ~exists().where(
        _LATER.c.retried_from_item_id == func.coalesce(_Q.retried_from_item_id, _Q.item_id),
        # Off the primary key: with statistics SQLite would walk every later id instead of the family's few rows.
        Unindexed(_LATER.c.item_id) > _Q.item_id,
    ),
)
# For reads of a few batches, which their batch ids find.
_COUNTED = and_(Unindexed(_Q.parent_item_id).is_(None), _NEWEST_RETRY)


def _after(keys: _Keys) -> ColumnElement[bool]:
    """The rows after the position bound as `after_0`, `after_1`, ... in the order of `keys` (True: descending)."""
    terms = []
    for i, (key, descending) in enumerate(keys):
        value = bindparam(f"after_{i}")
        equal = [earlier == bindparam(f"after_{j}") for j, (earlier, _) in enumerate(keys[:i])]
        terms.append(and_(*equal, key < value if descending else key > value))
    return or_(*terms)


def _keyset_page(
    ranked: Any, columns: Sequence[str], descending: Sequence[bool], after: bool, *conditions: ColumnElement[bool]
) -> Any:
    """The page of `ranked`, whose `key_<i>` columns are its order keys, after a position, in that order."""
    keys = [(ranked.c[f"key_{i}"], desc) for i, desc in enumerate(descending)]
    return (
        select(*(ranked.c[name] for name in columns), *(key for key, _ in keys))
        .where(*conditions, *([_after(keys)] if after else []))
        .order_by(*(key.desc() if desc else key.asc() for key, desc in keys))
        .limit(bindparam("limit"))
    )


def _record_of(user_id: ColumnElement[Any], batch_id: ColumnElement[Any]) -> ColumnElement[bool]:
    """The join to a batch's record, when its owner's: another account's batch of the same legacy id has none."""
    return and_(_B.queue_id == bindparam("queue_id"), _B.batch_id == batch_id, _B.user_id == user_id)


def _fact(name: str, user_id: ColumnElement[Any], batch_id: ColumnElement[Any]) -> ColumnElement[Any]:
    """A fact of the batch's record, else of its first item, so that no batch hides for want of its record."""
    first_item = (
        select(_FIRST.c[name])
        .where(
            Unindexed(_FIRST.c.queue_id) == bindparam("queue_id"),
            _FIRST.c.batch_id == batch_id,
            Unindexed(_FIRST.c.user_id) == user_id,
        )
        .order_by(_FIRST.c.item_id)
        .limit(fixed_limit(1))
        .scalar_subquery()
    )
    return case((_B.batch_id.is_(None), first_item), else_=_B[name])


@functools.cache
def _grouped(section: Section, by_owner: bool) -> Any:
    """The section's candidate batches: their counted items grouped, with only what decides section and order."""
    conditions = [Unindexed(_Q.queue_id) == bindparam("queue_id"), _Q.parent_item_id.is_(None), _NEWEST_RETRY]
    source: Any = session_queue
    if section != "history":
        found = [Unindexed(_Q.queue_id) == bindparam("queue_id"), _is("pending", "in_progress", "waiting")]
        if by_owner:
            found.append(_Q.user_id == bindparam("owner_id"))
        # Selected off every index, so that only the status index can find the rows.
        pair = (Unindexed(_Q.user_id).label("user_id"), Unindexed(_Q.batch_id).label("batch_id"))
        open_batches = select(*pair).where(*found).distinct().subquery("open_batches")
        on = and_(_Q.user_id == open_batches.c.user_id, _Q.batch_id == open_batches.c.batch_id)
        source = OrderedJoin(open_batches, session_queue, on)
    elif by_owner:
        conditions.append(_Q.user_id == bindparam("owner_id"))

    def count(*statuses: str) -> ColumnElement[Any]:
        return func.sum(case((_is(*statuses), 1), else_=0))

    pending, running = _is("pending"), _is("in_progress", "waiting")
    columns: dict[str, ColumnElement[Any]] = {"failed": count("failed"), "canceled": count("canceled")}
    if section == "now":
        columns["running"] = count("in_progress", "waiting")
        columns["running_since"] = func.coalesce(func.min(case((running, _Q.started_at))), literal("9999"))
    elif section == "next":
        columns["pending"], columns["running"] = count("pending"), count("in_progress", "waiting")
        columns["top_priority"] = func.max(case((pending, _Q.priority)))
        columns["first_pending"] = func.min(case((pending, _Q.item_id)))
    else:
        columns["open"] = count("pending", "in_progress", "waiting")
        columns["finished_at"] = func.coalesce(func.max(_Q.completed_at), func.max(_Q.updated_at))
    return (
        select(_Q.user_id, _Q.batch_id, *(value.label(name) for name, value in columns.items()))
        .select_from(source)
        .where(*conditions)
        .group_by(_Q.user_id, _Q.batch_id)
        .subquery("grouped")
    )


_SECTION_COLUMNS = ("user_id", "batch_id", "total_all", "total_failed", "total_canceled")


@functools.cache
def _section_page(section: Section, by_owner: bool, by_origin: bool, status: Optional[str], after: bool) -> Select[Any]:
    """A page of the section's batches in its order, each row with the section's totals across pages."""
    grouped = _grouped(section, by_owner)
    g = grouped.c
    keys: list[tuple[ColumnElement[Any], bool]]
    if section == "next":
        in_section = and_(g.pending > 0, g.running == 0)
        keys = [(g.top_priority, True), (g.first_pending, False)]
        if not by_owner:
            keys = [(case((g.user_id == bindparam("caller_id"), 0), else_=1), False), (g.user_id, False), *keys]
    else:
        in_section = g.running > 0 if section == "now" else g.open == 0
        first = g.running_since if section == "now" else g.finished_at
        keys = [(first, section == "history"), (g.batch_id, False), *([] if by_owner else [(g.user_id, False)])]
    conditions = [in_section]
    source: Any = grouped
    if by_origin:
        source = grouped.outerjoin(session_queue_batches, _record_of(g.user_id, g.batch_id))
        conditions.append(CaseInsensitiveLike(_fact("origin", g.user_id, g.batch_id), bindparam("origin_pattern")))
    ranked = (
        select(
            g.user_id,
            g.batch_id,
            g.failed,
            g.canceled,
            func.count().over().label("total_all"),
            func.sum(case((g.failed > 0, 1), else_=0)).over().label("total_failed"),
            func.sum(case((g.canceled > 0, 1), else_=0)).over().label("total_canceled"),
            *(key.label(f"key_{i}") for i, (key, _) in enumerate(keys)),
        )
        .select_from(source)
        .where(*conditions)
        .subquery("ranked")
    )
    # The status filter applies after the totals, which ignore it.
    by_status = [ranked.c[status] > 0] if status is not None else []
    return _keyset_page(ranked, _SECTION_COLUMNS, [desc for _, desc in keys], after, *by_status)


def _of_page(*conditions: ColumnElement[bool]) -> list[ColumnElement[bool]]:
    """A page's batches' counted items, by account and batch id: seeks of the rollup index."""
    return [
        Unindexed(_Q.queue_id) == bindparam("queue_id"),
        _Q.parent_item_id.is_(None),
        _Q.user_id.in_(bindparam("user_ids", expanding=True)),
        _Q.batch_id.in_(bindparam("batch_ids", expanding=True)),
        *conditions,
    ]


_completed = _is("completed")
_summarised = (
    select(
        _Q.user_id,
        _Q.batch_id,
        *(func.sum(case((_is(status), 1), else_=0)).label(status) for status in STATUSES),
        func.max(case((_is("pending"), _Q.priority))).label("top_priority"),
        func.min(_Q.started_at).label("started_at"),
        func.max(_Q.completed_at).label("completed_at"),
        func.min(case((_is("failed"), _Q.item_id))).label("first_failed"),
        func.avg(case((_completed, SecondsBetween(_Q.started_at, _Q.completed_at)))).label("avg_duration_s"),
        func.sum(case((_completed, _Q.result_count), else_=0)).label("result_total"),
    )
    .where(*_of_page(_NEWEST_RETRY))
    .group_by(_Q.user_id, _Q.batch_id)
    .subquery("summarised")
)
_S = _summarised.c
_FACTS = ("project_id", "origin", "destination", "created_at")
_SUMMARIES = select(
    *_summarised.c,
    *(_fact(name, _S.user_id, _S.batch_id).label(name) for name in _FACTS),
    _B.workflow_name,
    _B.sample_field_values,
    _B.variations,
    _B.runs,
    users.c.display_name,
    users.c.email,
).select_from(
    _summarised.outerjoin(session_queue_batches, _record_of(_S.user_id, _S.batch_id)).outerjoin(
        users, users.c.user_id == _S.user_id
    )
)
# Running items are never retried, nor completed ones superseded.
_RUNNING = select(_Q.user_id, _Q.batch_id, _Q.item_id, _Q.device, _Q.started_at).where(
    *_of_page(_is("in_progress", "waiting"))
)
_ERRORS = select(_Q.item_id, _Q.error_type, _Q.error_message).where(
    _Q.item_id.in_(bindparam("item_ids", expanding=True))
)
_newest = (
    select(
        _Q.user_id,
        _Q.batch_id,
        _Q.item_id,
        func.row_number()
        .over(partition_by=(_Q.user_id, _Q.batch_id), order_by=(_Q.completed_at.desc(), _Q.item_id.desc()))
        .label("n"),
    )
    .where(*_of_page(_completed))
    .subquery("newest")
)
_PREVIEWS = (
    select(_newest.c.user_id, _newest.c.batch_id, _Q.result_refs)
    .select_from(OrderedJoin(_newest, session_queue, _Q.item_id == _newest.c.item_id))
    .where(_newest.c.n <= PREVIEW_ITEMS)
    .order_by(_newest.c.user_id, _newest.c.batch_id, _newest.c.n)
)


ITEM_COLUMNS = (
    "item_id",
    "created_at",
    "status",
    "device",
    "started_at",
    "completed_at",
    "origin",
    "destination",
    "batch_id",
    "user_id",
    "user_display_name",
    "user_email",
    "field_values",
    "parent_item_id",
    "priority",
    "session_id",
    "error_type",
    "error_message",
    "result_refs",
    "retried_from_item_id",
)
"""The columns of an items page's rows, in their order: `SessionQueueItemSummary`'s."""


def _in_batch(by_owner: bool) -> list[ColumnElement[bool]]:
    # The batch index finds a batch's rows; an index on the queue or the account would read their whole history.
    conditions = [Unindexed(_Q.queue_id) == bindparam("queue_id"), _Q.batch_id == bindparam("batch_id")]
    if by_owner:
        conditions.append(Unindexed(_Q.user_id) == bindparam("owner_id"))
    return conditions


@functools.cache
def _batch_exists(by_owner: bool) -> Select[Any]:
    return select(literal(1)).where(*_in_batch(by_owner)).limit(fixed_limit(1))


_PENDING_OWNERS = (
    select(_Q.user_id)
    .where(*_in_batch(False), Unindexed(_Q.status) == literal("pending"))
    .distinct()
    .order_by(_Q.user_id)
)


_TOP_PENDING_OF_OWNER = select(func.max(_Q.priority)).where(
    Unindexed(_Q.queue_id) == bindparam("queue_id"),
    _is("pending"),
    _Q.user_id == bindparam("user_id"),
    _Q.batch_id != bindparam("batch_id"),
)
_SET_PENDING_PRIORITY = (
    update(session_queue)
    .where(
        Unindexed(_Q.queue_id) == bindparam("target_queue_id"),
        _Q.batch_id == bindparam("target_batch_id"),
        Unindexed(_Q.user_id) == bindparam("target_user_id"),
        Unindexed(_Q.status) == literal("pending"),
    )
    .values(priority=bindparam("new_priority"))
)


@functools.cache
def _retryable(by_owner: bool, by_batch: bool, by_origin: bool, except_origins: int) -> Select[Any]:
    """The ids of the counted items of these statuses, oldest first, up to a limit."""
    # A batch's few rows by the batch index; otherwise the status index finds the queue's live failures.
    status: ColumnElement[Any] = Unindexed(_Q.status) if by_batch else _Q.status
    conditions = [
        Unindexed(_Q.queue_id) == bindparam("queue_id"),
        status.in_(bindparam("statuses", expanding=True)),
        _COUNTED,
    ]
    if by_batch:
        conditions.append(_Q.batch_id == bindparam("batch_id"))
    if by_owner:
        conditions.append((Unindexed(_Q.user_id) if by_batch else _Q.user_id) == bindparam("owner_id"))
    if by_origin:
        conditions.append(CaseInsensitiveLike(_Q.origin, bindparam("origin_pattern")))
    if except_origins:
        excepted = (CaseInsensitiveLike(_Q.origin, bindparam(f"except_pattern_{i}")) for i in range(except_origins))
        conditions.append(or_(_Q.origin.is_(None), not_(or_(*excepted))))
    # Sorted after the index finds the rows: ordering by the key would walk the whole history in id order.
    return select(_Q.item_id).where(*conditions).order_by(Unindexed(_Q.item_id)).limit(bindparam("limit"))


@functools.cache
def _items_page(group: ItemGroup, by_owner: bool, after: bool) -> Select[Any]:
    """A page of the batch's counted items of the group in its order, each row with the group's total."""
    if group == "open":
        statuses = ("pending", "in_progress", "waiting")
        keys = [(case((_is("pending"), 1), else_=0), False), (_Q.priority, True), (_Q.item_id, False)]
    else:
        statuses = ("failed", "completed", "canceled")
        keys = [(case((_is("failed"), 0), (_is("completed"), 1), else_=2), False), (_Q.item_id, False)]
    columns = {name: _Q[name] for name in ITEM_COLUMNS if name in _Q}
    columns.update(user_display_name=users.c.display_name, user_email=users.c.email)
    ranked = (
        select(
            *(columns[name].label(name) for name in ITEM_COLUMNS),
            func.count().over().label("total"),
            *(key.label(f"key_{i}") for i, (key, _) in enumerate(keys)),
        )
        .select_from(session_queue.outerjoin(users, users.c.user_id == _Q.user_id))
        .where(*_in_batch(by_owner), Unindexed(_Q.status).in_([literal(status) for status in statuses]), _COUNTED)
        .subquery("ranked")
    )
    return _keyset_page(ranked, (*ITEM_COLUMNS, "total"), [desc for _, desc in keys], after)


_IMAGE_RECORDS = select(images.c.image_name, images.c.is_intermediate, images.c.image_category).where(
    images.c.image_name.in_(bindparam("names", expanding=True))
)
_VIDEO_RECORDS = select(videos.c.video_name, videos.c.is_intermediate, videos.c.video_category).where(
    videos.c.video_name.in_(bindparam("names", expanding=True))
)
_INSERT = insert(session_queue_batches)
_RECORD = select(*session_queue_batches.c).where(
    _B.queue_id == bindparam("queue_id"), _B.batch_id == bindparam("batch_id")
)
_RECORD_NAMES = tuple(column.name for column in session_queue_batches.c)


@functools.cache
def _restore(dialect_name: str) -> Any:
    return insert_ignore(dialect_name, session_queue_batches)


BatchKey = tuple[str, str]
"""A batch as its items' owner and its id."""


class BatchRow(NamedTuple):
    """A batch of a section page: its counted items' summary and what it was enqueued as."""

    user_id: str
    batch_id: str
    counts: dict[str, int]
    top_priority: Optional[int]
    started_at: Optional[str]
    completed_at: Optional[str]
    first_failed: Optional[int]
    avg_duration_s: Optional[float]
    result_total: int
    project_id: Optional[str]
    origin: Optional[str]
    destination: Optional[str]
    created_at: str
    workflow_name: Optional[str]
    sample_field_values: Optional[str]
    variations: Optional[str]
    runs: Optional[int]
    user_display_name: Optional[str]
    user_email: Optional[str]


class RunningItem(NamedTuple):
    item_id: int
    device: Optional[str]
    started_at: Optional[str]


class SectionPage(NamedTuple):
    batches: list[BatchRow]
    # The order keys of the page's last batch.
    last_keys: tuple[Any, ...]
    more: bool
    # The section's batches: all, with a failed item, with a canceled one.
    totals: tuple[int, int, int]
    running: dict[BatchKey, list[RunningItem]]
    errors: dict[int, tuple[Optional[str], Optional[str]]]
    # The stored results of each batch's newest completed items, newest first.
    previews: dict[BatchKey, list[Optional[str]]]


class ItemsPage(NamedTuple):
    rows: list[tuple[dict[str, Any], tuple[Any, ...]]]
    more: bool
    total: int


def _totals(row: Sequence[Any]) -> tuple[int, int, int]:
    total_all, failed, canceled = (int(value or 0) for value in row[2:5])
    return total_all, failed, canceled


def _parameters(after: Optional[Sequence[Any]], **values: Any) -> dict[str, Any]:
    return {**values, **{f"after_{i}": value for i, value in enumerate(after or ())}}


def _batch_row(row: Any) -> BatchRow:
    values = dict(row._mapping)
    counts = {status: int(values.pop(status) or 0) for status in STATUSES}
    values["result_total"] = int(values["result_total"] or 0)
    values["user_display_name"], values["user_email"] = values.pop("display_name"), values.pop("email")
    return BatchRow(counts=counts, **values)


class SessionQueueBatchQueries(QueryModule):
    @read
    def section_page(
        self,
        conn: Connection,
        queue_id: str,
        section: Section,
        *,
        owner_id: Optional[str],
        caller_id: str,
        origin_prefix: Optional[str],
        status: Optional[Literal["failed", "canceled"]],
        after: Optional[Sequence[Any]],
        limit: int,
    ) -> SectionPage:
        """Up to `limit` batches of the section (the account's, with `owner_id`) after the position `after`, with
        their running items, first errors and newest results. `caller_id`'s batches come first in `next` when
        `owner_id` is None."""
        by_owner, by_origin = owner_id is not None, origin_prefix is not None
        parameters = _parameters(
            after,
            queue_id=queue_id,
            owner_id=owner_id,
            caller_id=caller_id,
            origin_pattern=like_prefix(origin_prefix) if origin_prefix is not None else None,
            limit=limit + 1,
        )
        raw = conn.execute(_section_page(section, by_owner, by_origin, status, after is not None), parameters).all()
        if raw:
            totals = _totals(raw[0])
        else:
            # Past the last page, or no batch with the status: the totals of the section's first row.
            first = conn.execute(
                _section_page(section, by_owner, by_origin, None, False), {**parameters, "limit": 1}
            ).first()
            totals = _totals(first) if first is not None else (0, 0, 0)
        page = raw[:limit]
        if not page:
            return SectionPage([], (), False, totals, {}, {}, {})
        keys: list[BatchKey] = [(row[0], row[1]) for row in page]
        of_page = {
            "queue_id": queue_id,
            "user_ids": sorted({user_id for user_id, _ in keys}),
            "batch_ids": sorted({batch_id for _, batch_id in keys}),
        }
        found = {(row[0], row[1]): _batch_row(row) for row in conn.execute(_SUMMARIES, of_page)}
        batches = [found[key] for key in keys if key in found]
        running: dict[BatchKey, list[RunningItem]] = {}
        for user_id, batch_id, item_id, device, started_at in conn.execute(_RUNNING, of_page):
            running.setdefault((user_id, batch_id), []).append(RunningItem(int(item_id), device, started_at))
        failed_ids = sorted({batch.first_failed for batch in batches if batch.first_failed is not None})
        errors = {
            int(item_id): (error_type, error_message)
            for item_id, error_type, error_message in (
                conn.execute(_ERRORS, {"item_ids": failed_ids}) if failed_ids else []
            )
        }
        previews: dict[BatchKey, list[Optional[str]]] = {}
        for user_id, batch_id, result_refs in conn.execute(_PREVIEWS, of_page):
            previews.setdefault((user_id, batch_id), []).append(result_refs)
        last = page[-1]
        return SectionPage(
            batches, tuple(last[len(_SECTION_COLUMNS) :]), len(raw) > limit, totals, running, errors, previews
        )

    @read
    def batch_exists(self, conn: Connection, queue_id: str, batch_id: str, owner_id: Optional[str]) -> bool:
        """Whether the queue holds an item of the batch (one of the account's, with `owner_id`)."""
        parameters = {"queue_id": queue_id, "batch_id": batch_id, "owner_id": owner_id}
        return conn.execute(_batch_exists(owner_id is not None), parameters).first() is not None

    @read
    def pending_owners(self, conn: Connection, queue_id: str, batch_id: str) -> list[str]:
        """The accounts with pending items of the batch: one, but for a batch id shared before batches had owners."""
        return list(conn.execute(_PENDING_OWNERS, {"queue_id": queue_id, "batch_id": batch_id}).scalars().all())

    @read
    def top_pending_priority_of(self, conn: Connection, queue_id: str, user_id: str, except_batch_id: str) -> int:
        """The highest priority of the account's pending items outside the batch; 0 for none."""
        parameters = {"queue_id": queue_id, "user_id": user_id, "batch_id": except_batch_id}
        return int(conn.execute(_TOP_PENDING_OF_OWNER, parameters).scalar() or 0)

    @write
    def set_pending_priority(self, conn: Connection, queue_id: str, batch_id: str, user_id: str, priority: int) -> int:
        """Sets the priority of the account's items of the batch that are still pending; how many."""
        parameters = {
            "target_queue_id": queue_id,
            "target_batch_id": batch_id,
            "target_user_id": user_id,
            "new_priority": priority,
        }
        return conn.execute(_SET_PENDING_PRIORITY, parameters).rowcount

    @read
    def retryable_ids(
        self,
        conn: Connection,
        queue_id: str,
        *,
        statuses: Sequence[str],
        owner_id: Optional[str],
        batch_id: Optional[str],
        origin_prefix: Optional[str],
        except_origin_prefixes: Sequence[str],
        limit: int,
    ) -> list[int]:
        """The ids of up to `limit` counted items of the statuses, oldest first, narrowed by every filter given and
        without the items whose origin starts with one of `except_origin_prefixes`."""
        excepted = sorted(set(except_origin_prefixes))
        statement = _retryable(owner_id is not None, batch_id is not None, origin_prefix is not None, len(excepted))
        parameters = {
            **{f"except_pattern_{i}": like_prefix(prefix) for i, prefix in enumerate(excepted)},
            "queue_id": queue_id,
            "statuses": sorted(set(statuses)),
            "owner_id": owner_id,
            "batch_id": batch_id,
            "origin_pattern": like_prefix(origin_prefix) if origin_prefix is not None else None,
            "limit": limit,
        }
        return [int(item_id) for item_id in conn.execute(statement, parameters).scalars().all()]

    @read
    def items_page(
        self,
        conn: Connection,
        queue_id: str,
        batch_id: str,
        group: ItemGroup,
        *,
        owner_id: Optional[str],
        after: Optional[Sequence[Any]],
        limit: int,
    ) -> ItemsPage:
        """Up to `limit` of the batch's counted items of the group (the account's, with `owner_id`) after the
        position `after`, and the group's total."""
        by_owner = owner_id is not None
        parameters = _parameters(after, queue_id=queue_id, batch_id=batch_id, owner_id=owner_id, limit=limit + 1)
        raw = conn.execute(_items_page(group, by_owner, after is not None), parameters).all()
        total_at = len(ITEM_COLUMNS)
        if raw:
            total = int(raw[0][total_at])
        else:
            first = conn.execute(_items_page(group, by_owner, False), {**parameters, "limit": 1}).first()
            total = int(first[total_at]) if first is not None else 0
        rows = [
            (dict(zip(ITEM_COLUMNS, row[:total_at], strict=True)), tuple(row[total_at + 1 :])) for row in raw[:limit]
        ]
        return ItemsPage(rows, len(raw) > limit, total)

    @read
    def media_records(self, conn: Connection, refs: set[ResultRef]) -> dict[ResultRef, MediaRecord]:
        """The records of the given images and videos that exist."""
        records: dict[ResultRef, MediaRecord] = {}
        for kind, names in name_chunks(refs, IN_CHUNK):
            statement = _IMAGE_RECORDS if kind == "image" else _VIDEO_RECORDS
            for name, is_intermediate, category in conn.execute(statement, {"names": names}).all():
                records[ResultRef(kind=kind, name=name)] = MediaRecord(bool(is_intermediate), category)
        return records

    @read
    def record(self, conn: Connection, queue_id: str, batch_id: str) -> Optional[dict[str, Any]]:
        """The batch's record by column name; None if it has none."""
        row = conn.execute(_RECORD, {"queue_id": queue_id, "batch_id": batch_id}).first()
        return dict(zip(_RECORD_NAMES, row, strict=True)) if row is not None else None

    @write
    def insert(self, conn: Connection, values: dict[str, Any]) -> None:
        """Records a batch as enqueued; `created_at` is now unless given."""
        conn.execute(_INSERT, values)

    @write
    def restore(self, conn: Connection, record: dict[str, Any]) -> None:
        """Records a batch again as `record()` read it, unless its record exists."""
        conn.execute(_restore(conn.dialect.name), record)
