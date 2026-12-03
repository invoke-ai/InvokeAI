"""Canvas projects: their documents, revisions, and the board each one claims."""

import itertools
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, NamedTuple, Optional

from sqlalchemy import (
    ColumnElement,
    Connection,
    Row,
    and_,
    bindparam,
    case,
    delete,
    false,
    insert,
    literal,
    or_,
    select,
    union_all,
    update,
)

from invokeai.app.services.image_records.image_records_common import ASSETS_CATEGORIES, IMAGE_CATEGORIES
from invokeai.app.services.project_records.project_records_common import (
    ProjectBoardItemDTO,
    ProjectBoardSnapshotBoardDTO,
    ProjectBoardSnapshotDTO,
    ProjectRecordDTO,
    ProjectSummaryDTO,
    ProjectWorkspaceDTO,
)
from invokeai.app.services.shared.database.dialect import OrderedJoin
from invokeai.app.services.shared.database.queries.base import IN_CHUNK, QueryModule, locking, mapped, read, write
from invokeai.app.services.shared.database.schema.boards import board_images, board_videos, boards
from invokeai.app.services.shared.database.schema.images import images
from invokeai.app.services.shared.database.schema.projects import project_workspaces, projects
from invokeai.app.services.shared.database.schema.videos import videos


class LockedProject(NamedTuple):
    """A project's row as a transaction locked it."""

    revision: int
    minimum_canvas_schema_version: int
    minimum_document_schema_version: int
    board_id: str


_W = project_workspaces.c
_SUMMARY_COLUMNS = (
    projects.c.project_id,
    projects.c.board_id,
    projects.c.name,
    projects.c.revision,
    projects.c.minimum_canvas_schema_version,
    projects.c.minimum_document_schema_version,
    projects.c.created_at,
    projects.c.updated_at,
    _W.updated_at,
)
# The caller's workspace beside each project: `user_id` is the caller, who in 7.0 is always the owner.
_WITH_CALLERS_WORKSPACE = projects.outerjoin(
    project_workspaces, and_(_W.project_id == projects.c.project_id, _W.user_id == bindparam("user_id"))
)
_THE_PROJECT = (projects.c.user_id == bindparam("user_id"), projects.c.project_id == bindparam("project_id"))


_GET = select(*_SUMMARY_COLUMNS, projects.c.data).select_from(_WITH_CALLERS_WORKSPACE).where(*_THE_PROJECT)
_SUMMARY = select(*_SUMMARY_COLUMNS).select_from(_WITH_CALLERS_WORKSPACE).where(*_THE_PROJECT)
# Oldest first. Projects created in the same millisecond come in the order of their ids.
_SUMMARIES = (
    select(*_SUMMARY_COLUMNS)
    .select_from(_WITH_CALLERS_WORKSPACE)
    .where(projects.c.user_id == bindparam("user_id"))
    .order_by(projects.c.created_at, projects.c.project_id)
)
_BOARD_ID = select(projects.c.board_id).where(*_THE_PROJECT)
_REVISIONS = (
    select(projects.c.project_id, projects.c.revision, _W.revision)
    .select_from(_WITH_CALLERS_WORKSPACE)
    .where(
        projects.c.user_id == bindparam("user_id"), projects.c.project_id.in_(bindparam("project_ids", expanding=True))
    )
)
_OWNED_IDS = select(projects.c.project_id).where(
    projects.c.user_id == bindparam("user_id"), projects.c.project_id.in_(bindparam("project_ids", expanding=True))
)
_LOCK = (
    select(
        projects.c.revision,
        projects.c.minimum_canvas_schema_version,
        projects.c.minimum_document_schema_version,
        projects.c.board_id,
    )
    .where(*_THE_PROJECT)
    .with_for_update()
)
_THE_WORKSPACE = (_W.project_id == bindparam("project_id"), _W.user_id == bindparam("user_id"))
_WORKSPACE_MEMBERS = select(_W.user_id).where(_W.project_id == bindparam("project_id"))
_WORKSPACES_IN_OWNED = (
    select(_W.user_id, _W.project_id)
    .select_from(projects.join(project_workspaces, _W.project_id == projects.c.project_id))
    .where(projects.c.user_id == bindparam("user_id"))
)
_WORKSPACE = select(_W.data, _W.revision, _W.updated_at).where(*_THE_WORKSPACE)
_WORKSPACE_STAMP = select(_W.revision, _W.updated_at).where(*_THE_WORKSPACE)
_INSERT_WORKSPACE = insert(project_workspaces)
_SAVE_WORKSPACE = (
    update(project_workspaces)
    .where(_W.project_id == bindparam("target_project_id"), _W.user_id == bindparam("target_user_id"))
    .values(data=bindparam("new_data"), revision=_W.revision + 1)
)
_CLAIMANT = select(projects.c.user_id, projects.c.project_id).where(projects.c.board_id == bindparam("board_id"))
_INSERT = insert(projects)
_SAVE = (
    update(projects)
    .where(projects.c.user_id == bindparam("target_user_id"), projects.c.project_id == bindparam("target_project_id"))
    .values(
        name=bindparam("new_name"),
        data=bindparam("new_data"),
        minimum_canvas_schema_version=bindparam("new_minimum_canvas_schema_version"),
        minimum_document_schema_version=bindparam("new_minimum_document_schema_version"),
        revision=projects.c.revision + 1,
    )
)
_DELETE = delete(projects).where(*_THE_PROJECT)


def _shown_by_the_gallery(category: ColumnElement[str]) -> ColumnElement[bool]:
    # `other`, the canvas's private category, is in neither list: the gallery never shows it on a board.
    return category.in_([literal(each.value) for each in (*IMAGE_CATEGORIES, *ASSETS_CATEGORIES)])


# What the gallery shows on a board, of both kinds. `deleted_at` is not filtered: soft delete is unused, and no
# other board query consults it, so filtering here would make the snapshot disagree with the board's counts.
_PROJECT_MEMBERS = (
    boards.c.user_id == bindparam("user_id"),
    or_(boards.c.project_id == bindparam("project_id"), boards.c.board_id == bindparam("inbox_id")),
)
_PROJECT_BOARDS = (
    select(boards.c.board_id, boards.c.board_name, boards.c.archived)
    .where(*_PROJECT_MEMBERS)
    .order_by(case((boards.c.board_id == bindparam("inbox_id"), 0), else_=1), boards.c.created_at, boards.c.board_id)
)
_ITEMS = union_all(
    select(
        board_images.c.board_id.label("board_id"),
        literal("image").label("kind"),
        images.c.image_name.label("name"),
        images.c.image_category.label("category"),
        images.c.starred.label("starred"),
        images.c.created_at.label("created_at"),
    )
    .select_from(
        OrderedJoin(
            OrderedJoin(boards, board_images, boards.c.board_id == board_images.c.board_id),
            images,
            board_images.c.image_name == images.c.image_name,
        )
    )
    .where(
        *_PROJECT_MEMBERS,
        images.c.is_intermediate == false(),
        _shown_by_the_gallery(images.c.image_category),
    ),
    select(
        board_videos.c.board_id,
        literal("video"),
        videos.c.video_name,
        videos.c.video_category,
        videos.c.starred,
        videos.c.created_at,
    )
    .select_from(
        OrderedJoin(
            OrderedJoin(boards, board_videos, boards.c.board_id == board_videos.c.board_id),
            videos,
            board_videos.c.video_name == videos.c.video_name,
        )
    )
    .where(
        *_PROJECT_MEMBERS,
        videos.c.is_intermediate == false(),
        _shown_by_the_gallery(videos.c.video_category),
    ),
)
# Limit before ordering: an oversized project must not sort every item before it is refused.
_BOARD_ITEMS = _ITEMS.limit(bindparam("limit"))


# The fields `_SUMMARY_COLUMNS` select, in their order.
_SUMMARY_FIELDS = (
    "project_id",
    "board_id",
    "name",
    "revision",
    "minimum_canvas_schema_version",
    "minimum_document_schema_version",
    "created_at",
    "updated_at",
    "workspace_updated_at",
)
assert len(_SUMMARY_FIELDS) == len(_SUMMARY_COLUMNS)


def _summary_fields(row: Sequence[Any]) -> dict[str, Any]:
    return dict(zip(_SUMMARY_FIELDS, row[: len(_SUMMARY_FIELDS)], strict=True))


def _summary(row: Sequence[Any]) -> ProjectSummaryDTO:
    return ProjectSummaryDTO(**_summary_fields(row))


def _summary_or_none(row: Optional[Sequence[Any]]) -> Optional[ProjectSummaryDTO]:
    return _summary(row) if row is not None else None


def _summaries(rows: Sequence[Sequence[Any]]) -> list[ProjectSummaryDTO]:
    return [_summary(row) for row in rows]


def _record_or_none(row: Optional[Sequence[Any]]) -> Optional[ProjectRecordDTO]:
    if row is None:
        return None
    return ProjectRecordDTO(**_summary_fields(row), data=json.loads(row[-1]))


def _workspace_or_none(row: Optional[Sequence[Any]]) -> Optional[ProjectWorkspaceDTO]:
    if row is None:
        return None
    data, revision, updated_at = row
    return ProjectWorkspaceDTO(data=json.loads(data), revision=revision, updated_at=updated_at)


def _utc(moment: datetime) -> datetime:
    """The stored text names UTC without a zone; a backend that returns a zone-aware value is converted."""
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _stored_time_or_none(text: str) -> Optional[datetime]:
    """The stored creation time, or None when the text cannot be read as one (it is not the writers' form)."""
    try:
        return _utc(datetime.fromisoformat(text))
    except (ValueError, OverflowError):
        return None


def _board_snapshot_or_none(
    result: Optional[tuple[str, Sequence[Sequence[Any]], Sequence[Sequence[Any]]]],
) -> Optional[ProjectBoardSnapshotDTO]:
    if result is None:
        return None
    inbox_id, board_rows, item_rows = result
    snapshots = {
        board_id: ProjectBoardSnapshotBoardDTO(
            board_id=board_id, name=name, is_inbox=board_id == inbox_id, archived=archived, items=[]
        )
        for board_id, name, archived in board_rows
    }
    for board_id, kind, name, category, starred, created_at in sorted(item_rows, key=lambda row: (row[1], row[2])):
        snapshots[board_id].items.append(
            ProjectBoardItemDTO(
                kind=kind,
                name=name,
                category=category,
                starred=starred,
                # Stored as UTC text without a zone; the DTO states it.
                created_at=_stored_time_or_none(created_at),
            )
        )
    return ProjectBoardSnapshotDTO(boards=list(snapshots.values()))


class ProjectQueries(QueryModule):
    @mapped(_record_or_none)
    @read
    def get(self, conn: Connection, user_id: str, project_id: str) -> Optional[Row[Any]]:
        """The project with its document."""
        return conn.execute(_GET, {"user_id": user_id, "project_id": project_id}).first()

    @mapped(_summary_or_none)
    @read
    def summary(self, conn: Connection, user_id: str, project_id: str) -> Optional[Row[Any]]:
        """The project without its document."""
        return conn.execute(_SUMMARY, {"user_id": user_id, "project_id": project_id}).first()

    @mapped(_summaries)
    @read
    def summaries(self, conn: Connection, user_id: str) -> Sequence[Row[Any]]:
        """The account's projects without their documents, oldest first."""
        return conn.execute(_SUMMARIES, {"user_id": user_id}).all()

    @read
    def board_id(self, conn: Connection, user_id: str, project_id: str) -> Optional[str]:
        return conn.execute(_BOARD_ID, {"user_id": user_id, "project_id": project_id}).scalar_one_or_none()

    @read
    def revisions(
        self, conn: Connection, user_id: str, project_ids: Sequence[str]
    ) -> dict[str, tuple[int, Optional[int]]]:
        """(content revision, the account's workspace revision or None without one) of each of these project ids
        that names one of the account's projects."""
        found: dict[str, tuple[int, Optional[int]]] = {}
        for chunk in itertools.batched(project_ids, IN_CHUNK):
            rows: Sequence[Sequence[Any]] = conn.execute(
                _REVISIONS, {"user_id": user_id, "project_ids": list(chunk)}
            ).all()
            found.update((str(row[0]), (int(row[1]), None if row[2] is None else int(row[2]))) for row in rows)
        return found

    @read
    def owned_ids(self, conn: Connection, user_id: str, project_ids: Sequence[str]) -> set[str]:
        """Those of these project ids that name one of the account's projects."""
        owned: set[str] = set()
        for chunk in itertools.batched(project_ids, IN_CHUNK):
            owned.update(conn.execute(_OWNED_IDS, {"user_id": user_id, "project_ids": list(chunk)}).scalars().all())
        return owned

    @locking
    def lock(self, conn: Connection, user_id: str, project_id: str) -> Optional[LockedProject]:
        """Locks the project's row until the transaction ends: what a write of the project decides on, or None when
        there is no such project. Lock it before its board: rows are locked in that order."""
        row: Optional[Sequence[Any]] = conn.execute(_LOCK, {"user_id": user_id, "project_id": project_id}).first()
        if row is None:
            return None
        return LockedProject(*row)

    @read
    def claimant(self, conn: Connection, board_id: str) -> Optional[tuple[str, str]]:
        """The account and id of the project that claims the board, if one does."""
        row: Optional[Sequence[Any]] = conn.execute(_CLAIMANT, {"board_id": board_id}).first()
        if row is None:
            return None
        user_id, project_id = row
        return user_id, project_id

    @mapped(_board_snapshot_or_none)
    @read
    def board_snapshot(
        self, conn: Connection, user_id: str, project_id: str, limit: int
    ) -> Optional[tuple[str, Sequence[Row[Any]], Sequence[Row[Any]]]]:
        """Every project board, inbox first, and at most `limit` gallery items across them all, in one snapshot."""
        parameters = {"user_id": user_id, "project_id": project_id, "limit": limit}
        inbox_id = conn.execute(_BOARD_ID, parameters).scalar_one_or_none()
        if inbox_id is None:
            return None
        parameters["inbox_id"] = inbox_id
        board_rows = conn.execute(_PROJECT_BOARDS, parameters).all()
        item_rows = conn.execute(_BOARD_ITEMS, parameters).all()
        return inbox_id, board_rows, item_rows

    @write
    def insert(
        self,
        conn: Connection,
        *,
        project_id: str,
        user_id: str,
        name: str,
        data: str,
        board_id: str,
        minimum_canvas_schema_version: int,
        minimum_document_schema_version: int,
    ) -> None:
        conn.execute(
            _INSERT,
            {
                "project_id": project_id,
                "user_id": user_id,
                "name": name,
                "data": data,
                "board_id": board_id,
                "minimum_canvas_schema_version": minimum_canvas_schema_version,
                "minimum_document_schema_version": minimum_document_schema_version,
            },
        )

    @write
    def save(
        self,
        conn: Connection,
        *,
        user_id: str,
        project_id: str,
        name: str,
        data: str,
        minimum_canvas_schema_version: int,
        minimum_document_schema_version: int,
    ) -> None:
        """Writes the project as its next revision. The caller has locked it and checked the revision it saves over."""
        conn.execute(
            _SAVE,
            {
                "target_user_id": user_id,
                "target_project_id": project_id,
                "new_name": name,
                "new_data": data,
                "new_minimum_canvas_schema_version": minimum_canvas_schema_version,
                "new_minimum_document_schema_version": minimum_document_schema_version,
            },
        )

    @mapped(_workspace_or_none)
    @read
    def workspace(self, conn: Connection, user_id: str, project_id: str) -> Optional[Row[Any]]:
        """The account's workspace in the project, if it has saved one."""
        return conn.execute(_WORKSPACE, {"user_id": user_id, "project_id": project_id}).first()

    @read
    def workspace_members(self, conn: Connection, project_id: str) -> list[str]:
        """The accounts with a workspace in the project."""
        return list(conn.execute(_WORKSPACE_MEMBERS, {"project_id": project_id}).scalars().all())

    @read
    def workspaces_in_owned(self, conn: Connection, user_id: str) -> list[tuple[str, str]]:
        """(member, project) of every workspace in the account's projects, the account's own among them."""
        rows: Sequence[Sequence[Any]] = conn.execute(_WORKSPACES_IN_OWNED, {"user_id": user_id}).all()
        return [(row[0], row[1]) for row in rows]

    @read
    def workspace_stamp(self, conn: Connection, user_id: str, project_id: str) -> Optional[tuple[int, str]]:
        """The workspace's revision and when it was saved, without its document."""
        row: Optional[Sequence[Any]] = conn.execute(
            _WORKSPACE_STAMP, {"user_id": user_id, "project_id": project_id}
        ).first()
        return (row[0], row[1]) if row is not None else None

    @write
    def insert_workspace(self, conn: Connection, *, user_id: str, project_id: str, data: str) -> None:
        conn.execute(_INSERT_WORKSPACE, {"project_id": project_id, "user_id": user_id, "data": data})

    @write
    def save_workspace(self, conn: Connection, *, user_id: str, project_id: str, data: str) -> None:
        """Writes the workspace as its next revision. The caller has locked the project and checked the revision."""
        conn.execute(_SAVE_WORKSPACE, {"target_project_id": project_id, "target_user_id": user_id, "new_data": data})

    @write
    def delete(self, conn: Connection, user_id: str, project_id: str) -> None:
        conn.execute(_DELETE, {"user_id": user_id, "project_id": project_id})
