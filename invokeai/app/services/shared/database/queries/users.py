"""Accounts."""

import itertools
from collections.abc import Collection, Sequence
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from sqlalchemy import (
    ColumnElement,
    Connection,
    Row,
    String,
    and_,
    bindparam,
    delete,
    exists,
    func,
    insert,
    literal,
    or_,
    select,
    true,
    update,
)

from invokeai.app.services.fonts.fonts_common import FontScope, FontSource
from invokeai.app.services.shared.database.dialect import fixed_limit, fold_case
from invokeai.app.services.shared.database.queries.base import IN_CHUNK, QueryModule, locking, mapped, read, write
from invokeai.app.services.shared.database.schema.boards import board_members, boards
from invokeai.app.services.shared.database.schema.client_state import client_state
from invokeai.app.services.shared.database.schema.fonts import fonts
from invokeai.app.services.shared.database.schema.images import images
from invokeai.app.services.shared.database.schema.media_references import media_references
from invokeai.app.services.shared.database.schema.projects import project_workspaces, projects
from invokeai.app.services.shared.database.schema.session_queue import session_queue
from invokeai.app.services.shared.database.schema.style_presets import style_presets
from invokeai.app.services.shared.database.schema.system_prompts import system_prompts
from invokeai.app.services.shared.database.schema.users import users
from invokeai.app.services.shared.database.schema.videos import videos
from invokeai.app.services.shared.database.schema.wildcards import wildcards
from invokeai.app.services.shared.database.schema.workflows import workflow_library
from invokeai.app.services.shared.media_references import MediaReferenceOwnerKind
from invokeai.app.services.style_preset_records.style_preset_records_common import PresetType
from invokeai.app.services.system_prompt_records.system_prompt_records_common import BUNDLED_SYSTEM_PROMPT_ID_PREFIX
from invokeai.app.services.users.users_common import (
    ClientStateTransfer,
    SingleUserWork,
    SingleUserWorkConflicts,
    SingleUserWorkTransfer,
    UserDTO,
)
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowCategory

# Every query that yields a `UserDTO` selects these columns and maps them with `_user`. A projection copied
# per query drifts: `get_many` once missed `token_epoch` and reported every account it returned as never
# having rotated its password.
_USER_COLUMNS = (
    users.c.user_id,
    users.c.email,
    users.c.username,
    users.c.is_admin,
    users.c.is_active,
    users.c.created_at,
    users.c.updated_at,
    users.c.last_login_at,
    users.c.token_epoch,
    # An account without a password (made at an external sign-in, or `system`) stores an empty hash.
    (users.c.password_hash != literal("")).label("has_password"),
)
_IS_ACTIVE_ADMIN = (users.c.is_admin == true(), users.c.is_active == true())

_GET = select(*_USER_COLUMNS).where(users.c.user_id == bindparam("user_id"))
_GET_MANY = select(*_USER_COLUMNS).where(users.c.user_id.in_(bindparam("user_ids", expanding=True)))
_GET_BY_EMAIL = select(*_USER_COLUMNS).where(users.c.email == bindparam("email"))
# Candidates for an external identity's email; the service compares them again, folding ASCII case only.
_FIND_BY_EMAIL_IGNORING_CASE = select(*_USER_COLUMNS).where(func.lower(users.c.email) == func.lower(bindparam("email")))
_GET_BY_USERNAME = select(*_USER_COLUMNS).where(users.c.username_key == bindparam("username_key"))
_GET_PASSWORD_HASH = select(users.c.password_hash).where(users.c.user_id == bindparam("user_id"))
_GET_CREDENTIALS = select(*_USER_COLUMNS, users.c.password_hash).where(users.c.email == bindparam("email"))
_GET_CREDENTIALS_BY_USERNAME = select(*_USER_COLUMNS, users.c.password_hash).where(
    users.c.username_key == bindparam("username_key")
)
_PAGE = (
    select(*_USER_COLUMNS)
    .order_by(users.c.created_at.desc(), users.c.user_id)
    .limit(bindparam("limit"))
    .offset(bindparam("offset"))
)
_LOCK = select(users.c.user_id).where(users.c.user_id == bindparam("user_id")).with_for_update()
_COUNT_ACTIVE_ADMINS = select(func.count()).select_from(users).where(*_IS_ACTIVE_ADMIN)
_FIRST_ACTIVE_ADMIN = (
    select(*_USER_COLUMNS).where(*_IS_ACTIVE_ADMIN).order_by(users.c.created_at, users.c.user_id).limit(fixed_limit(1))
)
# --- Work an account owns, as a transfer to another account moves it ------------------------------------------------
#
# What moves is the source account's own work. What it owns only as a placeholder every account sees stays: bundled
# templates, prompts and workflows. Where the target already holds a row under the same per-account key (a wildcard
# name, a private font with the same content), the source's row stays where it is, so neither is lost or overwritten.
# The counts, the yes/no question and the transfer share one condition per kind, so that what is reported pending is
# exactly what a transfer moves.
_FROM = bindparam("from_user", type_=String())
_TO = bindparam("to_user", type_=String())

_W2 = wildcards.alias("target_wildcards")
_F2 = fonts.alias("target_fonts")
_ROOT = session_queue.alias("root_items")

_MOVABLE_PROJECT = projects.c.user_id == _FROM
# In 7.0 a workspace's user is always its project's owner, so the target holds none in the source's projects.
_MOVABLE_WORKSPACE = project_workspaces.c.user_id == _FROM
_MOVABLE_BOARD = boards.c.user_id == _FROM
_MOVABLE_IMAGE = images.c.user_id == _FROM
_MOVABLE_VIDEO = videos.c.user_id == _FROM
_MOVABLE_WORKFLOW = and_(
    workflow_library.c.user_id == _FROM, workflow_library.c.category != literal(WorkflowCategory.Default.value)
)
_MOVABLE_STYLE_PRESET = and_(style_presets.c.user_id == _FROM, style_presets.c.type == literal(PresetType.User.value))
_MOVABLE_SYSTEM_PROMPT = and_(
    system_prompts.c.user_id == _FROM, system_prompts.c.id.not_like(literal(BUNDLED_SYSTEM_PROMPT_ID_PREFIX + "%"))
)
# The source's rows of the keyed kinds, and whether the target already holds the same key.
_OWN_WILDCARD = wildcards.c.user_id == _FROM
_WILDCARD_TAKEN = exists().where(_W2.c.user_id == _TO, _W2.c.name == wildcards.c.name)
_PRIVATE_UPLOAD = (literal(FontSource.UPLOADED.value), literal(FontScope.PRIVATE.value))
_OWN_FONT = and_(fonts.c.owner_id == _FROM, fonts.c.source == _PRIVATE_UPLOAD[0], fonts.c.scope == _PRIVATE_UPLOAD[1])
_FONT_TAKEN = exists().where(
    _F2.c.owner_id == _TO,
    _F2.c.source == _PRIVATE_UPLOAD[0],
    _F2.c.scope == _PRIVATE_UPLOAD[1],
    _F2.c.content_hash == fonts.c.content_hash,
)
_MOVABLE_WILDCARD = and_(_OWN_WILDCARD, ~_WILDCARD_TAKEN)
_MOVABLE_FONT = and_(_OWN_FONT, ~_FONT_TAKEN)
# Not what is running: an item in progress or waiting, and every item of its workflow-call tree, carries its owner in
# the running session and its events. A pending root has not started; a finished item whose root finished is history,
# and a retry runs as its owner. A pending child belongs to a running root.
_QUEUE_PENDING = literal("pending")
_QUEUE_FINISHED = tuple(literal(status) for status in ("completed", "failed", "canceled"))
_MOVABLE_QUEUE_ITEM = and_(
    session_queue.c.user_id == _FROM,
    or_(
        and_(session_queue.c.status == _QUEUE_PENDING, session_queue.c.parent_item_id.is_(None)),
        and_(
            session_queue.c.status.in_(_QUEUE_FINISHED),
            # By the root's primary key, not a scan of every unfinished item.
            ~exists().where(_ROOT.c.item_id == session_queue.c.root_item_id, _ROOT.c.status.not_in(_QUEUE_FINISHED)),
        ),
    ),
)
# In `SingleUserWork` field order.
_MOVABLE: tuple[tuple[Any, ColumnElement[bool]], ...] = (
    (projects, _MOVABLE_PROJECT),
    (project_workspaces, _MOVABLE_WORKSPACE),
    (boards, _MOVABLE_BOARD),
    (images, _MOVABLE_IMAGE),
    (videos, _MOVABLE_VIDEO),
    (workflow_library, _MOVABLE_WORKFLOW),
    (style_presets, _MOVABLE_STYLE_PRESET),
    (system_prompts, _MOVABLE_SYSTEM_PROMPT),
    (wildcards, _MOVABLE_WILDCARD),
    (fonts, _MOVABLE_FONT),
    (session_queue, _MOVABLE_QUEUE_ITEM),
)


def _count(table: Any, condition: ColumnElement[bool]) -> Any:
    return select(func.count()).select_from(table).where(condition).scalar_subquery()


_COUNT_MOVABLE_WORK = select(*(_count(table, condition) for table, condition in _MOVABLE))
# Stops at the first row found: the unauthenticated setup status asks it.
_HAS_MOVABLE_WORK = select(
    or_(*(select(literal(1)).select_from(table).where(condition).exists() for table, condition in _MOVABLE))
)
# In `SingleUserWorkConflicts` field order: what stays with the source because the target holds its key.
_COUNT_CONFLICTS = select(
    _count(wildcards, and_(_OWN_WILDCARD, _WILDCARD_TAKEN)),
    _count(fonts, and_(_OWN_FONT, _FONT_TAKEN)),
)
# The source's queue items not finished, locked until the transaction ends: a claim of one waits for the transfer,
# then runs the item as whoever owns it by then. A locking read sees the latest committed status.
_LOCK_UNFINISHED_QUEUE_ITEMS = (
    select(session_queue.c.status)
    .where(session_queue.c.user_id == _FROM, session_queue.c.status.not_in(_QUEUE_FINISHED))
    .with_for_update()
)


def _keep_updated_at(table: Any) -> dict[str, Any]:
    # A change of owner is not an edit: listings sorted by when a row was last changed keep their order.
    return {"updated_at": table.c.updated_at} if "updated_at" in table.c else {}


def _move(table: Any, condition: ColumnElement[bool], owner: str = "user_id") -> Any:
    return update(table).where(condition).values({owner: _TO, **_keep_updated_at(table)})


# The rows of a kind whose condition reads the table being changed are found first, then moved by key: MySQL refuses
# an UPDATE whose condition reads its own table. The moves keep `from_user` in their condition, and the lock the caller
# holds (`DatabaseLock.ADMIN_ACCOUNTS`) keeps two transfers from interleaving.
def _move_by_key(table: Any, key: str, owner: str = "user_id") -> Any:
    return _move(table, and_(table.c[owner] == _FROM, table.c[key].in_(bindparam("keys", expanding=True))), owner=owner)


_MOVABLE_KEYS = {
    "wildcards": select(wildcards.c.id).where(_MOVABLE_WILDCARD),
    "fonts": select(fonts.c.id).where(_MOVABLE_FONT),
    "queue_items": select(session_queue.c.item_id).where(_MOVABLE_QUEUE_ITEM),
}
_MOVE_BY_KEY = {
    "wildcards": _move_by_key(wildcards, "id"),
    "fonts": _move_by_key(fonts, "id", owner="owner_id"),
    # Only items still pending or finished: the caller holds the source's unfinished items locked.
    "queue_items": update(session_queue)
    .where(
        session_queue.c.user_id == _FROM,
        session_queue.c.item_id.in_(bindparam("keys", expanding=True)),
        session_queue.c.status.in_((_QUEUE_PENDING, *_QUEUE_FINISHED)),
    )
    .values(user_id=_TO, updated_at=session_queue.c.updated_at),
}
# Projects before their boards, as every transaction that changes both locks them.
_MOVE = {
    "projects": _move(projects, _MOVABLE_PROJECT),
    "project_workspaces": _move(project_workspaces, _MOVABLE_WORKSPACE),
    "boards": _move(boards, _MOVABLE_BOARD),
    "images": _move(images, _MOVABLE_IMAGE),
    "videos": _move(videos, _MOVABLE_VIDEO),
    "workflows": _move(workflow_library, _MOVABLE_WORKFLOW),
    "style_presets": _move(style_presets, _MOVABLE_STYLE_PRESET),
    "system_prompts": _move(system_prompts, _MOVABLE_SYSTEM_PROMPT),
}
# The owner of a board is never one of its members: a membership the target held on a board it receives is subsumed.
_DROP_SUBSUMED_MEMBERSHIPS = delete(board_members).where(
    board_members.c.user_id == _TO,
    board_members.c.board_id.in_(select(boards.c.board_id).where(_MOVABLE_BOARD)),
)
# A document's media references are indexed under its owner, who deletes and rewrites them with it.
_R = media_references.c


def _move_references(kind: MediaReferenceOwnerKind, owner_ids: Any) -> Any:
    return (
        update(media_references)
        .where(_R.owner_kind == literal(kind), _R.user_id == _FROM, _R.owner_id.in_(owner_ids))
        .values(user_id=_TO)
    )


_MOVE_DOCUMENT_REFERENCES = (
    _move_references("project", select(projects.c.project_id).where(projects.c.user_id == _TO)),
    _move_references(
        "project_workspace", select(project_workspaces.c.project_id).where(project_workspaces.c.user_id == _TO)
    ),
    _move_references("workflow", select(workflow_library.c.workflow_id).where(workflow_library.c.user_id == _TO)),
)
# Interface state moves on its own: only to a new account (which holds none) at setup, and back to `system`. Where the
# target holds the key, the source's entry stays, so neither is overwritten.
_C2 = client_state.alias("target_client_state")
_OWN_CLIENT_STATE = client_state.c.user_id == _FROM
_CLIENT_STATE_TAKEN = exists().where(_C2.c.user_id == _TO, _C2.c.key == client_state.c.key)
_MOVABLE_CLIENT_STATE_KEYS = select(client_state.c.key).where(_OWN_CLIENT_STATE, ~_CLIENT_STATE_TAKEN)
_COUNT_CLIENT_STATE_CONFLICTS = select(_count(client_state, and_(_OWN_CLIENT_STATE, _CLIENT_STATE_TAKEN)))
_MOVE_CLIENT_STATE = (
    _move_by_key(client_state, "key"),
    update(media_references)
    .where(
        _R.owner_kind == literal("client_state"),
        _R.user_id == _FROM,
        _R.owner_id.in_(bindparam("keys", expanding=True)),
    )
    .values(user_id=_TO),
)


class Unchanged(Enum):
    UNCHANGED = "unchanged"


# Passed for a `username` or `email` that stays as it is, since None clears it.
UNCHANGED = Unchanged.UNCHANGED

_INSERT = insert(users)
# An UPDATE reserves bind names that equal column names for its SET clause.
_RECORD_LOGIN = update(users).where(users.c.user_id == bindparam("target_user_id"))
_DELETE = delete(users).where(users.c.user_id == bindparam("user_id"))
_RAISE_TOKEN_EPOCH = (
    update(users).where(users.c.user_id == bindparam("target_user_id")).values(token_epoch=users.c.token_epoch + 1)
)


def _user(row: Sequence[Any]) -> UserDTO:
    # Unpacked rather than read by name: a lookup by name on a row costs ten times one by position.
    (
        user_id,
        email,
        username,
        is_admin,
        is_active,
        created_at,
        updated_at,
        last_login_at,
        token_epoch,
        has_password,
    ) = row
    return UserDTO(
        user_id=user_id,
        email=email,
        username=username,
        is_admin=is_admin,
        is_active=is_active,
        created_at=datetime.fromisoformat(created_at),
        updated_at=datetime.fromisoformat(updated_at),
        last_login_at=datetime.fromisoformat(last_login_at) if last_login_at else None,
        token_epoch=token_epoch,
        has_password=bool(has_password),
    )


def _user_or_none(row: Optional[Sequence[Any]]) -> Optional[UserDTO]:
    return _user(row) if row is not None else None


def _users(rows: Sequence[Sequence[Any]]) -> list[UserDTO]:
    return [_user(row) for row in rows]


def _users_by_id(rows: Sequence[Sequence[Any]]) -> dict[str, UserDTO]:
    return {user.user_id: user for user in map(_user, rows)}


def _credentials(row: Optional[Sequence[Any]]) -> Optional[tuple[UserDTO, str]]:
    return (_user(row[:-1]), row[-1]) if row is not None else None


class UserQueries(QueryModule):
    @mapped(_user_or_none)
    @read
    def get(self, conn: Connection, user_id: str) -> Optional[Row[Any]]:
        return conn.execute(_GET, {"user_id": user_id}).first()

    @mapped(_users_by_id)
    @read
    def get_many(self, conn: Connection, user_ids: Collection[str]) -> list[Row[Any]]:
        """The accounts with these ids, keyed by id; unknown ids are absent."""
        rows: list[Row[Any]] = []
        for chunk in itertools.batched(dict.fromkeys(user_ids), IN_CHUNK):
            rows.extend(conn.execute(_GET_MANY, {"user_ids": list(chunk)}).all())
        return rows

    @mapped(_user_or_none)
    @read
    def get_by_email(self, conn: Connection, email: str) -> Optional[Row[Any]]:
        return conn.execute(_GET_BY_EMAIL, {"email": email}).first()

    @mapped(_users)
    @read
    def find_by_email_ignoring_case(self, conn: Connection, email: str) -> Sequence[Row[Any]]:
        """The accounts whose email equals this one when `lower()` folds both; the caller narrows them."""
        return conn.execute(_FIND_BY_EMAIL_IGNORING_CASE, {"email": email}).all()

    @mapped(_user_or_none)
    @read
    def get_by_username(self, conn: Connection, username: str) -> Optional[Row[Any]]:
        """The account with this username, ignoring case."""
        return conn.execute(_GET_BY_USERNAME, {"username_key": fold_case(username)}).first()

    @read
    def get_password_hash(self, conn: Connection, user_id: str) -> Optional[str]:
        return conn.execute(_GET_PASSWORD_HASH, {"user_id": user_id}).scalar_one_or_none()

    @mapped(_credentials)
    @read
    def get_credentials_by_username(self, conn: Connection, username: str) -> Optional[Row[Any]]:
        """The account with this username, ignoring case, and its password hash."""
        return conn.execute(_GET_CREDENTIALS_BY_USERNAME, {"username_key": fold_case(username)}).first()

    @mapped(_credentials)
    @read
    def get_credentials(self, conn: Connection, email: str) -> Optional[Row[Any]]:
        """The account with this email and its password hash."""
        return conn.execute(_GET_CREDENTIALS, {"email": email}).first()

    @locking
    def lock(self, conn: Connection, user_id: str) -> None:
        """Locks the account's row until the transaction ends, for a change that reads the account to decide."""
        conn.execute(_LOCK, {"user_id": user_id}).all()

    @mapped(_users)
    @read
    def page(self, conn: Connection, limit: int, offset: int) -> Sequence[Row[Any]]:
        """Accounts, newest first."""
        return conn.execute(_PAGE, {"limit": limit, "offset": offset}).all()

    @read
    def count_active_admins(self, conn: Connection) -> int:
        return conn.execute(_COUNT_ACTIVE_ADMINS).scalar_one()

    @mapped(_user_or_none)
    @read
    def first_active_admin(self, conn: Connection) -> Optional[Row[Any]]:
        return conn.execute(_FIRST_ACTIVE_ADMIN).first()

    @mapped(lambda row: SingleUserWork(**dict(zip(SingleUserWork.model_fields, row, strict=True))))
    @read
    def movable_work(self, conn: Connection, from_user: str, to_user: str) -> Row[Any]:
        """What `transfer_work` would move from `from_user` to `to_user`."""
        return conn.execute(_COUNT_MOVABLE_WORK, {"from_user": from_user, "to_user": to_user}).one()

    @read
    def has_movable_work(self, conn: Connection, from_user: str) -> bool:
        """Whether `transfer_work` would move anything from `from_user` to an account that holds nothing."""
        return bool(conn.execute(_HAS_MOVABLE_WORK, {"from_user": from_user, "to_user": None}).scalar_one())

    @write
    def queue_started(self, conn: Connection, from_user: str, pending_counts: bool = False) -> bool:
        """Locks `from_user`'s unfinished queue items until the transaction ends; whether any of them has started
        (an item in progress or waiting, which a running workflow-call tree always has), or with `pending_counts`,
        whether there is any."""
        statuses = conn.execute(_LOCK_UNFINISHED_QUEUE_ITEMS, {"from_user": from_user}).scalars().all()
        return any(pending_counts or status != "pending" for status in statuses)

    @write
    def transfer_work(self, conn: Connection, from_user: str, to_user: str) -> SingleUserWorkTransfer:
        """Moves `from_user`'s work to `to_user`, as `movable_work` counts it, with the media references its
        documents hold. The caller holds `DatabaseLock.ADMIN_ACCOUNTS`, and has checked `queue_started` in the same
        transaction: a running job reads and saves as its owner."""
        owners = {"from_user": from_user, "to_user": to_user}
        moved: dict[str, int] = {}
        conn.execute(_DROP_SUBSUMED_MEMBERSHIPS, owners)
        for kind, statement in _MOVE.items():
            moved[kind] = conn.execute(statement, owners).rowcount
        for statement in _MOVE_DOCUMENT_REFERENCES:
            conn.execute(statement, owners)
        for kind, find in _MOVABLE_KEYS.items():
            keys = list(conn.execute(find, owners).scalars().all())
            moved[kind] = 0
            for chunk in itertools.batched(keys, IN_CHUNK):
                moved[kind] += conn.execute(_MOVE_BY_KEY[kind], {**owners, "keys": list(chunk)}).rowcount
        conflicts = conn.execute(_COUNT_CONFLICTS, owners).one()
        return SingleUserWorkTransfer(
            moved=SingleUserWork(**moved),
            skipped=SingleUserWorkConflicts(**dict(zip(SingleUserWorkConflicts.model_fields, conflicts, strict=True))),
        )

    @write
    def transfer_client_state(self, conn: Connection, from_user: str, to_user: str) -> ClientStateTransfer:
        """Moves `from_user`'s saved interface state, with the media it references, to `to_user`; an entry whose key
        `to_user` holds stays."""
        owners = {"from_user": from_user, "to_user": to_user}
        keys = list(conn.execute(_MOVABLE_CLIENT_STATE_KEYS, owners).scalars().all())
        moved = 0
        for chunk in itertools.batched(keys, IN_CHUNK):
            parameters = {**owners, "keys": list(chunk)}
            moved += conn.execute(_MOVE_CLIENT_STATE[0], parameters).rowcount
            conn.execute(_MOVE_CLIENT_STATE[1], parameters)
        return ClientStateTransfer(moved, conn.execute(_COUNT_CLIENT_STATE_CONFLICTS, owners).scalar_one())

    @write
    def insert(
        self,
        conn: Connection,
        *,
        user_id: str,
        email: Optional[str],
        username: Optional[str],
        password_hash: str,
        is_admin: bool,
    ) -> None:
        conn.execute(
            _INSERT,
            {
                "user_id": user_id,
                "email": email,
                "username": username,
                "username_key": fold_case(username) if username is not None else None,
                "password_hash": password_hash,
                "is_admin": is_admin,
            },
        )

    @write
    def update(
        self,
        conn: Connection,
        user_id: str,
        *,
        username: str | None | Unchanged = UNCHANGED,
        email: str | None | Unchanged = UNCHANGED,
        password_hash: Optional[str] = None,
        is_admin: Optional[bool] = None,
        is_active: Optional[bool] = None,
    ) -> None:
        """Changes the given fields; None leaves a field as it is, but for `username` and `email`, which None clears
        and `UNCHANGED` leaves. A new password hash also raises the account's token epoch, which revokes every token
        issued before it."""
        changes: dict[str, Any] = {}
        if username is not UNCHANGED:
            changes["username"] = username
            changes["username_key"] = fold_case(username) if username is not None else None
        if email is not UNCHANGED:
            changes["email"] = email
        if password_hash is not None:
            changes["password_hash"] = password_hash
        if password_hash is not None or email is not UNCHANGED:
            # In SQL, so concurrent changes cannot read, increment and write over each other.
            changes["token_epoch"] = users.c.token_epoch + 1
        if is_admin is not None:
            changes["is_admin"] = is_admin
        if is_active is not None:
            changes["is_active"] = is_active
        if changes:
            conn.execute(update(users).where(users.c.user_id == user_id).values(changes))

    @write
    def raise_token_epoch(self, conn: Connection, user_id: str) -> None:
        """Revokes every token issued to the account so far."""
        conn.execute(_RAISE_TOKEN_EPOCH, {"target_user_id": user_id})

    @write
    def record_login(self, conn: Connection, user_id: str, at: datetime) -> None:
        # ISO 8601 with its UTC offset, as last_login_at has always been stored: the API reports it as an aware
        # time.
        conn.execute(_RECORD_LOGIN, {"target_user_id": user_id, "last_login_at": at.isoformat()})

    @write
    def delete(self, conn: Connection, user_id: str) -> None:
        conn.execute(_DELETE, {"user_id": user_id})
