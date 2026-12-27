"""Opening the database a config names: the SQLite file in `db_dir`, or the MySQL or MariaDB database of `db_url`."""

import hashlib
import os
import re
from logging import Logger
from typing import Any, Mapping, Optional

from sqlalchemy import inspect

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.image_files.image_files_base import ImageFileStorageBase
from invokeai.app.services.shared.database.database import (
    Database,
    is_credential_option,
    parse_database_url,
    redacted_url,
)
from invokeai.app.services.shared.sqlite_migrator.migration_loader import MigrationBuildContext, build_migrations
from invokeai.app.services.shared.sqlite_migrator.sqlite_migrator_impl import Migrator, NoImageFiles

# The oldest servers the layer is tested on and relies on (window functions, `JSON_TABLE`, `FOR SHARE`, NO PAD
# binary collations).
MINIMUM_SERVER_VERSIONS = {"mysql": (8, 4), "mariadb": (10, 11)}
# A project document is up to 32 MiB, and a statement carries it with room to spare; MariaDB's default is 16 MiB.
MINIMUM_MAX_ALLOWED_PACKET = 64 * 1024 * 1024


class DatabaseSetupError(RuntimeError):
    """The configured database cannot be used as it is set up; the message says what to change."""


def open_database(config: InvokeAIAppConfig, logger: Logger) -> Database:
    """Opens the database the config names, as it is: no checks, no migration."""
    if config.db_url:
        if config.use_memory_db:
            raise DatabaseSetupError("`use_memory_db` and `db_url` exclude each other: set one of them")
        return Database.open_url(config.db_url, logger)
    db_path = None if config.use_memory_db else config.db_path
    return Database.open_sqlite(db_path, logger, verbose=config.log_sql, synchronous=config.db_synchronous)


def database_environment_variable(config: InvokeAIAppConfig) -> Optional[str]:
    """The environment variable that sets the database the config names, if one does: a process started without it
    opens another database."""
    variable = "INVOKEAI_DB_URL" if config.db_url else "INVOKEAI_DB_DIR"
    return variable if any(name.upper() == variable and value for name, value in os.environ.items()) else None


# URL option names that name the user are left out of a database identity, as are credential options.
_USER_OPTIONS = ("user", "username")
# URL options that make the MySQL driver read connection settings from a file the id cannot cover.
_OPTION_FILE_OPTIONS = ("read_default_file", "read_default_group")


def _effective_socket(query: Mapping[str, Any]) -> Optional[str]:
    """The path the driver connects to for the URL's `unix_socket` option, or None when the option is not one path:
    resolved against the working directory and through every link, as the kernel does when the driver connects. A
    Linux abstract-namespace name (leading NUL) is not a file, and an option given several times cannot be connected
    with; both are taken as given."""
    value = query.get("unix_socket")
    if not isinstance(value, str) or not value or value.startswith("\0"):
        return None
    return os.path.realpath(value)


def pin_database_location(config: InvokeAIAppConfig) -> None:
    """Fix where the config's database is as it resolves now, so a later open goes to the place `database_identity`
    names even if a directory link or the working directory changes in between: a SQLite file's directory is pinned
    in `db_dir`, and the URL's `unix_socket` is replaced by its effective path. The id is the same before and after.
    Raises `ValueError`, without repeating the URL, for a URL that cannot be read."""
    if config.db_url:
        url = parse_database_url(config.db_url)
        socket = _effective_socket(url.query)
        if socket is not None:
            config.db_url = url.update_query_dict({"unix_socket": socket}).render_as_string(hide_password=False)
    elif not config.use_memory_db:
        config.db_dir = config.db_path.parent


def database_identity(config: InvokeAIAppConfig) -> str:
    """A stable id of where the config's database is, so a tool that listed its accounts can refuse to act when the
    config now points elsewhere: the SQLite file's path as the server opens it (directory links resolved, a link at the
    file itself not followed), or the backend, host, port, database name and URL options of an external database, all
    but its user (`user`, `username`) and its credential options (names containing `pass`), which can hold secrets.
    A `unix_socket` option is identified by the path the driver connects to: resolved from the working directory and
    through links, so one relative name in two directories is two ids.
    The driver merges every option into the connection, and any of them may route it, so an unknown option is part
    of the id. The id does not say what is at that place: a database replaced there keeps its id.
    Another spelling of the same location may only cause a refusal. Raises `ValueError`, without repeating the URL,
    for a URL that cannot be read. `unbindable_reason` names what the id cannot cover."""
    if config.db_url:
        url = parse_database_url(config.db_url)
        database = url.database or ""
        if any(character in database for character in ":@/"):
            raise ValueError(
                "The database URL cannot be read. Percent-encode the characters @ : / % # in its user name and "
                "password, e.g. @ as %40."
            )
        query = dict(url.query)
        if (socket := _effective_socket(query)) is not None:
            query["unix_socket"] = socket
        options = sorted(
            (key, value if isinstance(value, str) else tuple(value))
            for key, value in query.items()
            if key.lower() not in _USER_OPTIONS and not is_credential_option(key)
        )
        identity = f"url:{url.get_backend_name()}|{(url.host or '').lower()}|{url.port}|{database}|{options!r}"
    elif config.use_memory_db:
        identity = "memory"
    else:
        identity = "sqlite:" + str(config.db_path)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def unbindable_reason(config: InvokeAIAppConfig) -> Optional[str]:
    """Why `database_identity` cannot vouch for the database this config opens, or None. A database file that is a
    link: the id is the link's own path, so it cannot tell that the link now points at another database, and following
    the link instead would split the journal files from the server's. A URL with an option file: the driver reads the
    host, port, database or user from it, and the id does not cover those. Safe to show: no URL values."""
    if config.db_url:
        used = sorted(key for key in parse_database_url(config.db_url).query if key in _OPTION_FILE_OPTIONS)
        if used:
            return f"A database URL that uses an option file ({', '.join(used)})"
    elif not config.use_memory_db and os.path.islink(config.db_path):
        return "A database file that is a link"
    return None


def init_database(config: InvokeAIAppConfig, logger: Logger, image_files: ImageFileStorageBase) -> Database:
    """Opens the app's database and brings it to the newest schema.

    A server database is checked first, and this process takes its instance lock before it migrates or anything
    else starts: one process at a time serves a database.

    :param image_files: The image files service, which some migrations need.
    """
    database = open_database(config, logger)
    try:
        if database.dialect_name != "sqlite":
            check_server(database)
            database.hold_instance_lock()
            _warn_when_new_beside_sqlite(database, config, logger)
        _migrator(database, config, logger, image_files).run_migrations()
    except BaseException:
        database.dispose()
        raise
    return database


def open_migrated_database(config: InvokeAIAppConfig, logger: Logger) -> Database:
    """Opens the database for a tool that runs beside or instead of the app: it must be at the newest schema, which
    the app brings it to when it starts."""
    if not config.db_url and not config.use_memory_db and not config.db_path.exists():
        # Opening it would create an empty database that the app, configured elsewhere, would never use.
        raise DatabaseSetupError(f"There is no database at {config.db_path}: is this the InvokeAI root you meant?")
    database = open_database(config, logger)
    try:
        if _migrator(database, config, logger, NoImageFiles()).has_pending_migrations():
            raise DatabaseSetupError(
                "The database has not been updated to this version of InvokeAI yet: start InvokeAI once, then run "
                "this again"
            )
    except BaseException:
        database.dispose()
        raise
    return database


def open_copy_target(url: str, logger: Logger) -> tuple[Database, int]:
    """Opens the server database `invoke-db-copy` fills: checked as the app checks it, held as the app holds it,
    and empty. Also its `max_allowed_packet`."""
    database = Database.open_url(url, logger)
    try:
        max_allowed_packet = check_server(database)
        database.hold_instance_lock()
        with database.begin(write=False) as conn:
            if inspect(conn).get_table_names():
                raise DatabaseSetupError(
                    "The target database is not empty: copy into a new, empty database, so nothing in it is mixed "
                    "with or overwritten by the copy. If an earlier copy failed, or InvokeAI has started on it, drop "
                    "it and create it again empty"
                )
    except BaseException:
        database.dispose()
        raise
    return database, max_allowed_packet


def redacted_database_url(url: Optional[str]) -> Optional[str]:
    """The URL with its password masked, for logs and the runtime config."""
    if not url:
        return url
    try:
        return redacted_url(parse_database_url(url))
    except ValueError:
        # Not a URL that could be opened either; show none of it.
        return "***"


def _migrator(
    database: Database, config: InvokeAIAppConfig, logger: Logger, image_files: ImageFileStorageBase
) -> Migrator:
    migrator = Migrator(database)
    for migration in build_migrations(MigrationBuildContext(app_config=config, logger=logger, image_files=image_files)):
        migrator.register_migration(migration)
    return migrator


def check_server(database: Database) -> int:
    """Refuses a server too old, or one that takes too small a statement; its `max_allowed_packet`."""
    with database.begin(write=False) as conn:
        version_text = str(conn.exec_driver_sql("SELECT VERSION()").scalar_one())
        max_allowed_packet = int(conn.exec_driver_sql("SELECT @@max_allowed_packet").scalar_one())
    minimum = MINIMUM_SERVER_VERSIONS[database.dialect_name]
    version = _version_of(version_text)
    if version < minimum:
        product = "MariaDB" if database.dialect_name == "mariadb" else "MySQL"
        raise DatabaseSetupError(
            f"{product} {version_text} is too old: InvokeAI needs {product} {minimum[0]}.{minimum[1]} or newer"
        )
    if max_allowed_packet < MINIMUM_MAX_ALLOWED_PACKET:
        raise DatabaseSetupError(
            f"The server's max_allowed_packet is {max_allowed_packet // (1024 * 1024)} MiB; InvokeAI needs at least "
            f"{MINIMUM_MAX_ALLOWED_PACKET // (1024 * 1024)} MiB to store large projects. Set it in the server's "
            "configuration, e.g. `max_allowed_packet=64M` under [mysqld], and restart the server."
        )
    return max_allowed_packet


def _version_of(version_text: str) -> tuple[int, int]:
    match = re.match(r"(\d+)\.(\d+)", version_text)
    if match is None:
        raise DatabaseSetupError(f"The database server reports a version InvokeAI cannot read: {version_text!r}")
    return int(match.group(1)), int(match.group(2))


def _warn_when_new_beside_sqlite(database: Database, config: InvokeAIAppConfig, logger: Logger) -> None:
    with database.begin(write=False) as conn:
        empty = not inspect(conn).get_table_names()
    if empty and config.db_path.exists():
        logger.warning(
            f"The database {redacted_database_url(config.db_url)} is new, and InvokeAI starts it empty, but there is "
            f"a SQLite database at {config.db_path}. To keep its boards, images, workflows and settings, stop "
            "InvokeAI and copy it over with `invoke-db-copy` before using the new database."
        )
