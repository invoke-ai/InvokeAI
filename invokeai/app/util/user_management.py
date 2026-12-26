"""User management command entry points for InvokeAI.

These functions are registered as console scripts in pyproject.toml and can be
called from the command line after installing the package:

    invoke-useradd   -- add a user
    invoke-userdel   -- delete a user
    invoke-userlist  -- list users, or with --installation show the installation the commands act on
    invoke-usermod   -- modify a user
"""

import argparse
import getpass
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, NoReturn

_root_help = (
    "Path to the InvokeAI root directory. If omitted, the root is resolved in this order: "
    "the $INVOKEAI_ROOT environment variable, the active virtual environment's parent directory, "
    "or $HOME/invokeai."
)
_config_help = (
    "Path to the invokeai.yaml configuration file, as for invokeai-web --config (a relative path is relative to the "
    "root). Use the one the server runs with, so the database matches. If omitted, the root's invokeai.yaml is used."
)

_expect_database_id_help = (
    "Act only on the database with this id, as `invoke-userlist --installation --json` printed it as database_id; if "
    "the configuration now selects another, stop with exit status 3 before opening any database. A SQLite database "
    "file that is a link, and a URL with read_default_file or read_default_group, are refused: the id cannot cover "
    "where they lead."
)
# The exit status for `--expect-database-id` not matching, which a caller can tell from a generic failure.
_DATABASE_CHANGED = 3

# The configuration file the entry point was given with --config; `_cli_config` reads it.
_config_file: Path | None = None
# Whether the entry point reports errors as JSON on stderr (`invoke-userlist --json`) instead of as text.
_json_errors = False
# The configuration this run loaded, so the configuration that was checked is the one the command uses;
# `_select_install` resets it.
_loaded_config: Any = None
# The database id the caller listed accounts from (`--expect-database-id`); the command acts on no other database.
_expected_database_id: str | None = None

# These commands write to the database from their own process, so they cannot raise the
# in-process event that makes a running server re-authorize immediately. What the server
# derives from the database per request — REST authorization, queue-item execution, media
# reads and saves — changes the moment this commits. What it caches or has already started
# does not: an already open socket keeps the rooms it joined at connect time, and a queue
# item already inside a node runs that node out, until the server's periodic revalidation
# sweep notices (see SOCKET_REVALIDATION_INTERVAL_SECONDS in api/sockets.py).
_LIVE_SERVER_NOTE = (
    "   ℹ️  A running server applies this to new requests immediately; already-open\n"
    "      connections are re-checked within about a minute."
)


def _config_failure(error: BaseException, source: Path | None) -> str:
    """What to tell the user about a configuration that cannot be read. It names the source and the settings at
    fault, never a value: a validation or YAML error quotes the rejected text, and `db_url` can hold a password.
    `source` is the configuration file, or None for the environment."""
    import yaml
    from pydantic import ValidationError

    where = str(source) if source is not None else "INVOKEAI_ environment variables"
    for candidate in (error, error.__cause__):
        if isinstance(candidate, ValidationError):
            names = sorted({".".join(str(part) for part in e["loc"]) for e in candidate.errors(include_input=False)})
            return f"{where} has invalid settings: {', '.join(names)}"
        if isinstance(candidate, yaml.YAMLError):
            mark = getattr(candidate, "problem_mark", None)
            line = f" at line {mark.line + 1}" if mark is not None else ""
            return f"Configuration file {where} is not valid YAML{line}"
    if isinstance(error, OSError) and error.strerror:
        # The file that failed need not be the configuration: a backup copy made while migrating it is another.
        if error.filename is not None and (source is None or Path(str(error.filename)).resolve() != source.resolve()):
            return f"Cannot read or write {error.filename}: {error.strerror}"
        if isinstance(error, FileNotFoundError):
            return f"Configuration file {where} does not exist"
        return f"Cannot read {where}: {error.strerror}"
    return f"{where} is not a valid InvokeAI configuration ({type(error).__name__})"


def _database_id(config: Any) -> str:
    from invokeai.app.services.shared.database.startup import database_identity

    try:
        return database_identity(config)
    except ValueError as e:
        _fail(str(e))


_CANNOT_BIND = (
    "{what} cannot be bound to the listed database: manage the accounts with invoke-userlist and invoke-usermod in a "
    "terminal, without --expect-database-id."
)


def _bind_to_expected_database(config: Any) -> None:
    """Stop unless `config` names the database `--expect-database-id` listed. The location is pinned first
    (`pin_database_location`: the SQLite directory, or the URL's socket path, resolved once), then identified, so the
    database that is checked is the one that is opened, whatever a link or the working directory does meanwhile. What
    the id cannot cover is refused (`unbindable_reason`)."""
    from invokeai.app.services.shared.database.startup import pin_database_location, unbindable_reason

    try:
        pin_database_location(config)
    except ValueError as e:
        _fail(str(e))
    if _database_id(config) != _expected_database_id:
        _fail("The database changed since the accounts were listed: load them again.", status=_DATABASE_CHANGED)
    if reason := unbindable_reason(config):
        _fail(_CANNOT_BIND.format(what=reason))


def _cli_config() -> Any:
    """The install's config, from the environment and its `invokeai.yaml` as the app reads them: where its database
    is (`db_dir`, `db_url`), and its other paths. Loaded once per run, and checked against `--expect-database-id`
    when it is, before anything opens the database."""
    global _loaded_config
    if _loaded_config is not None:
        return _loaded_config
    from invokeai.app.services.config import get_config
    from invokeai.app.services.config.config_default import INIT_FILE, load_config_from_root

    try:
        root = get_config().root_path
    except Exception as e:
        _fail(_config_failure(e, None))
    try:
        config = load_config_from_root(root, _config_file)
    except Exception as e:
        _fail(_config_failure(e, _config_file or root / INIT_FILE))
    if _expected_database_id is not None:
        _bind_to_expected_database(config)
    _loaded_config = config
    return config


def _add_install_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", "-r", help=_root_help)
    parser.add_argument("--config", dest="config_file", help=_config_help)
    parser.add_argument("--expect-database-id", help=_expect_database_id_help)


def _fail(message: str, status: int = 1) -> NoReturn:
    if _json_errors:
        print(json.dumps({"error": message}), file=sys.stderr)
    else:
        line = f"❌ Error: {message}"
        try:
            print(line)
        except UnicodeEncodeError:
            # A stdout that cannot encode the marker must not replace the exit status with a traceback.
            encoding = sys.stdout.encoding or "ascii"
            print(line.encode(encoding, errors="backslashreplace").decode(encoding))
    sys.exit(status)


def _select_install(args: argparse.Namespace, json_errors: bool = False) -> None:
    """Point the command at the installation the arguments name; the server's own `--root` and `--config`. An empty
    value, or a config file that does not exist, stops the command before it opens any database: treated as
    omitted, an empty shell variable would quietly open another installation's database."""
    global _config_file, _json_errors, _loaded_config, _expected_database_id
    _json_errors = json_errors
    _config_file = None
    _loaded_config = None
    _expected_database_id = args.expect_database_id
    if args.expect_database_id is not None and not args.expect_database_id:
        _fail("--expect-database-id is empty")
    if args.root is not None:
        if not args.root:
            _fail("--root is empty")
        os.environ["INVOKEAI_ROOT"] = args.root
    from invokeai.app.services.config import get_config

    # Read once, guarded, before anything imports a module that reads it unguarded (a logger built at import time):
    # a rejected INVOKEAI_ value must not reach the output as a traceback. It is cached, so later calls reuse it.
    try:
        root = get_config().root_path
    except Exception as e:
        _fail(_config_failure(e, None))
    if args.config_file is not None:
        if not args.config_file:
            _fail("--config is empty")
        _config_file = root / args.config_file
        if not _config_file.is_file():
            _fail(f"Configuration file {_config_file} does not exist")
    if _expected_database_id is not None:
        # Before any prompt: nothing is asked, or opened, for a database other than the one listed.
        _cli_config()


def _prepare_deleted_user_fonts(config: Any, db: Any, user_id: str, logger: Any) -> tuple[Any | None, tuple[str, ...]]:
    """Snapshot private managed paths before the user-row foreign-key cascade."""
    try:
        from invokeai.app.services.fonts.fonts_default import FontService

        fonts = FontService(
            db,
            fonts_dir=config.fonts_path,
            storage_dir=config.fonts_storage_path,
            logger=logger,
            max_upload_bytes=config.max_font_upload_bytes,
            max_library_bytes=config.max_font_library_bytes,
        )
        return fonts, fonts.prepare_user_cleanup(user_id)
    except Exception:
        logger.warning("Unable to snapshot fonts before deleting user %s", user_id, exc_info=True)
        return None, ()


def _cleanup_deleted_user_fonts(fonts: Any | None, user_id: str, storage_paths: tuple[str, ...], logger: Any) -> None:
    """Best-effort cleanup of only the paths captured for a deleted user."""
    if fonts is None:
        return
    try:
        fonts.cleanup_user(user_id, storage_paths)
    except Exception:
        logger.warning("Unable to clean up fonts after deleting user %s", user_id, exc_info=True)


def _find_user(user_service: Any, identifier: str) -> Any:
    """The account a username or an email names (an identifier with an @ is an email), or None."""
    identifier = identifier.strip()
    if "@" not in identifier:
        return user_service.get_by_username(identifier)
    return user_service.get_by_email(identifier)


def _login_name(user: Any) -> str:
    """What an account is called: its username, else its email."""
    return user.username or user.email


def _print_account(user: Any) -> None:
    print(f"   User ID: {user.user_id}")
    print(f"   Username: {user.username or '(not set)'}")
    print(f"   Email: {user.email or '(not set)'}")
    print(f"   Admin: {'Yes' if user.is_admin else 'No'}")
    print(f"   Active: {'Yes' if user.is_active else 'No'}")


_USER_HELP = "Username or email address of the account"
_EMAIL_HELP = "Email address of the account (for older scripts; --user takes a username or an email)"


def _account_option(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str | None:
    """The account the command names, by --user or --email; None if it names none."""
    if args.user and args.email:
        parser.error("give --user or --email, not both")
    if args.email and "@" not in args.email:
        parser.error("--email needs an email address; use --user for a username")
    return args.user or args.email


# ---------------------------------------------------------------------------
# useradd
# ---------------------------------------------------------------------------


def _print_transfer(transfer: Any, client_state: Any = None) -> None:
    moved = {kind: count for kind, count in transfer.moved.model_dump().items() if count}
    skipped = {kind: count for kind, count in transfer.skipped.model_dump().items() if count}
    if client_state is not None:
        moved.update({"client_state": client_state.moved} if client_state.moved else {})
        skipped.update({"client_state": client_state.skipped} if client_state.skipped else {})
    print(f"   Moved: {', '.join(f'{kind}={count}' for kind, count in moved.items()) or 'nothing'}")
    if skipped:
        print(
            "   Left in place, as the receiving account already holds the same name or key: "
            + ", ".join(f"{kind}={count}" for kind, count in skipped.items())
        )


def _failure_reason(error: Exception) -> str:
    from invokeai.app.services.shared.database.errors import TransientDatabaseError

    return "the database is busy; try again" if isinstance(error, TransientDatabaseError) else str(error)


def _transfer_single_user_work(user_service: Any, admin_id: str) -> bool:
    """Give an administrator the work of single-user mode, as the Users page's **Transfer to me** does."""
    try:
        transfer, client_state = user_service.transfer_single_user_work(admin_id, with_client_state=True)
    except Exception as e:
        # Whatever went wrong, the account may already exist: the caller says so, and how to transfer later.
        print(f"❌ The work of single-user mode was not transferred: {_failure_reason(e)}")
        return False
    print("✅ Transferred the work of single-user mode.")
    _print_transfer(transfer, client_state)
    return True


_TRANSFER_LATER = (
    "   The account was created. Transfer the work later from the Users page, or with\n"
    '   invoke-usermod --user "{name}" --transfer-single-user-work'
)


def _add_user_interactive(is_admin: bool = False) -> bool:
    """Add a user interactively by prompting for details. `is_admin` skips asking whether it is an administrator."""
    from invokeai.app.services.auth.password_utils import validate_password_strength
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_common import UserCreateRequest
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    print("=== Add InvokeAI User ===\n")

    username = input("Username (optional if you give an email): ").strip() or None
    email = input("Email address (optional if you give a username): ").strip() or None
    if not username and not email:
        print("Error: A username or an email is required")
        return False

    while True:
        password = getpass.getpass("Password: ")
        password_confirm = getpass.getpass("Confirm password: ")

        if password != password_confirm:
            print("Error: Passwords do not match. Please try again.\n")
            continue

        is_valid, error_msg = validate_password_strength(password)
        if not is_valid:
            print(f"Error: {error_msg}\n")
            continue

        break

    if not is_admin:
        is_admin = input("Make this user an administrator? (y/N): ").strip().lower() in ("y", "yes")
    transfer_work = is_admin and input(
        "Transfer the work of single-user mode to this administrator? (y/N): "
    ).strip().lower() in ("y", "yes")

    try:
        config = _cli_config()
        db = open_migrated_database(config, InvokeAILogger.get_logger())
        user_service = UserService(db)

        user_data = UserCreateRequest(email=email, username=username, password=password, is_admin=is_admin)
        user = user_service.create(user_data)

        print("\n✅ User created successfully!")
        _print_account(user)
        if transfer_work and not _transfer_single_user_work(user_service, user.user_id):
            print(_TRANSFER_LATER.format(name=_login_name(user)))
            return False
        return True

    except ValueError as e:
        print(f"\n❌ Error: {e}")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback

        traceback.print_exc()
        return False


def _add_user_cli(
    email: str | None,
    password: str,
    username: str | None = None,
    is_admin: bool = False,
    transfer_work: bool = False,
) -> bool:
    """Add a user via CLI arguments."""
    from invokeai.app.services.auth.password_utils import validate_password_strength
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_common import UserCreateRequest
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    is_valid, error_msg = validate_password_strength(password)
    if not is_valid:
        print(f"❌ Password validation failed: {error_msg}")
        return False

    try:
        config = _cli_config()
        db = open_migrated_database(config, InvokeAILogger.get_logger())
        user_service = UserService(db)

        user_data = UserCreateRequest(email=email, username=username, password=password, is_admin=is_admin)
        user = user_service.create(user_data)

        print("✅ User created successfully!")
        _print_account(user)
        if transfer_work and not _transfer_single_user_work(user_service, user.user_id):
            print(_TRANSFER_LATER.format(name=_login_name(user)))
            return False
        return True

    except ValueError as e:
        print(f"❌ Error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback

        traceback.print_exc()
        return False


def useradd() -> None:
    """Entry point for ``invoke-useradd``."""
    parser = argparse.ArgumentParser(
        description="Add a user to the InvokeAI database",
        epilog="Without --username, --email or --password, the script runs in interactive mode.",
    )
    _add_install_args(parser)
    parser.add_argument("--username", "--name", "-n", dest="username", help="Username (--name is its old name)")
    parser.add_argument("--email", "-e", help="User email address (optional if there is a username)")
    parser.add_argument(
        "--password",
        "-p",
        help="User password (visible in the process list and shell history; prefer interactive mode)",
    )
    parser.add_argument("--admin", "-a", action="store_true", help="Make user an administrator")
    parser.add_argument(
        "--transfer-single-user-work",
        action="store_true",
        help="With --admin: also give the new administrator the work made in single-user mode",
    )

    args = parser.parse_args()
    if args.transfer_single_user_work and not (args.admin and (args.username or args.email)):
        parser.error("--transfer-single-user-work requires --admin and --username or --email")

    _select_install(args)

    if args.email or args.username or args.password:
        if not (args.email or args.username) or not args.password:
            print("❌ Error: --password and --username or --email are required when using CLI mode")
            print("   Run without arguments for interactive mode")
            sys.exit(1)
        success = _add_user_cli(args.email, args.password, args.username, args.admin, args.transfer_single_user_work)
    else:
        success = _add_user_interactive(args.admin)

    sys.exit(0 if success else 1)


# ---------------------------------------------------------------------------
# userdel
# ---------------------------------------------------------------------------


def _delete_user_interactive() -> bool:
    """Delete a user interactively by prompting for a username or an email."""
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    print("=== Delete InvokeAI User ===\n")

    identifier = input("Username or email address of user to delete: ").strip()
    if not identifier:
        print("Error: A username or an email is required")
        return False

    try:
        config = _cli_config()
        logger = InvokeAILogger.get_logger(config=config)
        db = open_migrated_database(config, logger)
        user_service = UserService(db)

        user = _find_user(user_service, identifier)
        if not user:
            print(f"\n❌ Error: No user found with username or email '{identifier}'")
            return False

        print("\nUser to delete:")
        _print_account(user)

        confirm = input("\n⚠️  Are you sure you want to delete this user? (yes/no): ").strip().lower()
        if confirm not in ("yes", "y"):
            print("Deletion cancelled.")
            return False

        fonts, font_storage_paths = _prepare_deleted_user_fonts(config, db, user.user_id, logger)
        user_service.delete(user.user_id)
        _cleanup_deleted_user_fonts(fonts, user.user_id, font_storage_paths, logger)
        print("\n✅ User deleted successfully!")
        print(_LIVE_SERVER_NOTE)
        return True

    except ValueError as e:
        print(f"\n❌ Error: {e}")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback

        traceback.print_exc()
        return False


def _delete_user_cli(identifier: str, force: bool = False) -> bool:
    """Delete a user via CLI arguments."""
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    try:
        config = _cli_config()
        logger = InvokeAILogger.get_logger(config=config)
        db = open_migrated_database(config, logger)
        user_service = UserService(db)

        user = _find_user(user_service, identifier)
        if not user:
            print(f"❌ Error: No user found with username or email '{identifier}'")
            return False

        if not force:
            print("User to delete:")
            _print_account(user)

            confirm = input("\n⚠️  Are you sure you want to delete this user? (yes/no): ").strip().lower()
            if confirm not in ("yes", "y"):
                print("Deletion cancelled.")
                return False

        fonts, font_storage_paths = _prepare_deleted_user_fonts(config, db, user.user_id, logger)
        user_service.delete(user.user_id)
        _cleanup_deleted_user_fonts(fonts, user.user_id, font_storage_paths, logger)
        print("✅ User deleted successfully!")
        print(_LIVE_SERVER_NOTE)
        return True

    except ValueError as e:
        print(f"❌ Error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback

        traceback.print_exc()
        return False


def userdel() -> None:
    """Entry point for ``invoke-userdel``."""
    parser = argparse.ArgumentParser(
        description="Delete a user from the InvokeAI database",
        epilog="Without --user or --email, the script runs in interactive mode.",
    )
    _add_install_args(parser)
    parser.add_argument("--user", "-u", help=_USER_HELP)
    parser.add_argument("--email", "-e", help=_EMAIL_HELP)
    parser.add_argument("--force", "-f", action="store_true", help="Delete without confirmation prompt")

    args = parser.parse_args()
    account = _account_option(parser, args)

    _select_install(args)

    if account:
        success = _delete_user_cli(account, args.force)
    else:
        success = _delete_user_interactive()

    sys.exit(0 if success else 1)


# ---------------------------------------------------------------------------
# userlist
# ---------------------------------------------------------------------------


def _list_users_table() -> bool:
    """List all users in a formatted table."""
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    try:
        config = _cli_config()
        logger = InvokeAILogger.get_logger(config=config)
        db = open_migrated_database(config, logger)
        user_service = UserService(db)
        users = user_service.list_users()

        if not users:
            print("No users found in database.")
            return True

        print("\n=== InvokeAI Users ===\n")
        print(f"{'User ID':<36} {'Username':<20} {'Email':<30} {'Admin':<8} {'Active':<8}")
        print("-" * 108)

        for user in users:
            user_id = user.user_id
            email = (user.email or "")[:29]
            name = (user.username or "")[:19]
            is_admin = "Yes" if user.is_admin else "No"
            is_active = "Yes" if user.is_active else "No"
            print(f"{user_id:<36} {name:<20} {email:<30} {is_admin:<8} {is_active:<8}")

        print(f"\nTotal users: {len(users)}")
        return True

    except Exception as e:
        print(f"Error listing users: {e}")
        return False


# The JSON output is the command's whole stdout and its errors one JSON object on stderr: nothing may log beside them.
_silent_logger = logging.getLogger("invokeai.user_management.silent")
_silent_logger.addHandler(logging.NullHandler())
_silent_logger.propagate = False


def _show_installation(as_json: bool) -> bool:
    """Print the installation the user commands act on, without opening its database."""
    from invokeai.app.services.shared.database.startup import database_environment_variable

    config = _cli_config()
    database = "external database" if config.db_url else str(config.db_path)
    variable = database_environment_variable(config)
    if as_json:
        info = {
            "root": str(config.root_path),
            "config_file": str(config.config_file_path),
            "database": database,
            "database_set_by": variable,
            "database_id": _database_id(config),
        }
        print(json.dumps(info, indent=2))
    else:
        print(f"Root: {config.root_path}")
        print(f"Config file: {config.config_file_path}")
        print(f"Database: {database}" + (f" (set by {variable})" if variable else ""))
    return True


def _list_users_json() -> bool:
    """List all users in JSON format."""
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_default import UserService

    try:
        config = _cli_config()
        db = open_migrated_database(config, _silent_logger)
        user_service = UserService(db)
        users = user_service.list_users()

        users_data = [
            {
                "id": user.user_id,
                "username": user.username,
                "email": user.email,
                "is_admin": user.is_admin,
                "is_active": user.is_active,
            }
            for user in users
        ]

        print(json.dumps(users_data, indent=2))
        return True

    except Exception as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return False


def userlist() -> None:
    """Entry point for ``invoke-userlist``."""
    parser = argparse.ArgumentParser(
        description="List users from the InvokeAI database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  invoke-userlist
  invoke-userlist --json
  invoke-userlist --installation --json
""",
    )
    _add_install_args(parser)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output users in JSON format instead of table",
    )
    parser.add_argument(
        "--installation",
        action="store_true",
        help="Show the installation the user commands act on (root, config file, database) instead of the users; "
        "never opens the database",
    )

    args = parser.parse_args()

    _select_install(args, json_errors=args.json)

    if args.installation:
        success = _show_installation(args.json)
    else:
        success = _list_users_json() if args.json else _list_users_table()
    sys.exit(0 if success else 1)


# ---------------------------------------------------------------------------
# usermod
# ---------------------------------------------------------------------------


def _modify_user_interactive() -> bool:
    """Modify a user interactively by prompting for details."""
    from invokeai.app.services.auth.password_utils import validate_password_strength
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_common import UserUpdateRequest
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    print("=== Modify InvokeAI User ===\n")

    identifier = input("Username or email address of user to modify: ").strip()
    if not identifier:
        print("Error: A username or an email is required")
        return False

    try:
        config = _cli_config()
        db = open_migrated_database(config, InvokeAILogger.get_logger())
        user_service = UserService(db)

        user = _find_user(user_service, identifier)
        if not user:
            print(f"\n❌ Error: No user found with username or email '{identifier}'")
            return False

        print("\nCurrent user details:")
        _print_account(user)

        print("\n--- What would you like to change? (leave blank to keep current value) ---\n")

        new_name = input(f"New username [{user.username or '(not set)'}]: ").strip()
        username = new_name if new_name else None

        change_password = input("Change password? (y/N): ").strip().lower()
        password = None
        if change_password in ("y", "yes"):
            while True:
                password = getpass.getpass("New password: ")
                if not password:
                    print("Keeping existing password.")
                    password = None
                    break

                password_confirm = getpass.getpass("Confirm new password: ")

                if password != password_confirm:
                    print("Error: Passwords do not match. Please try again.\n")
                    continue

                is_valid, error_msg = validate_password_strength(password)
                if not is_valid:
                    print(f"Error: {error_msg}\n")
                    continue

                break

        change_admin = input("Change admin status? (y/N): ").strip().lower()
        is_admin = None
        if change_admin in ("y", "yes"):
            is_admin_input = (
                input(f"Make administrator? [current: {'Yes' if user.is_admin else 'No'}] (y/N): ").strip().lower()
            )
            is_admin = is_admin_input in ("y", "yes")

        if username is None and password is None and is_admin is None:
            print("\nNo changes requested. User not modified.")
            return True

        changes = UserUpdateRequest(username=username, password=password, is_admin=is_admin)
        updated_user = user_service.update(user.user_id, changes)

        print("\n✅ User updated successfully!")
        _print_account(updated_user)
        if password is not None or is_admin is not None:
            print(_LIVE_SERVER_NOTE)
        return True

    except ValueError as e:
        print(f"\n❌ Error: {e}")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback

        traceback.print_exc()
        return False


def _modify_user_cli(
    identifier: str,
    username: str | None = None,
    password: str | None = None,
    is_admin: bool | None = None,
    new_email: str | None = None,
    link_proxy_id: str | None = None,
    unlink_identity: str | None = None,
    list_identities: bool = False,
) -> bool:
    """Modify a user via CLI arguments."""
    from invokeai.app.services.auth.password_utils import validate_password_strength
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_common import UserUpdateRequest
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    if password is not None:
        is_valid, error_msg = validate_password_strength(password)
        if not is_valid:
            print(f"❌ Password validation failed: {error_msg}")
            return False

    applied: list[str] = []
    try:
        config = _cli_config()
        db = open_migrated_database(config, InvokeAILogger.get_logger())
        user_service = UserService(db)

        user = _find_user(user_service, identifier)
        if not user:
            print(f"❌ Error: No user found with username or email '{identifier}'")
            return False

        if (
            username is None
            and password is None
            and is_admin is None
            and new_email is None
            and link_proxy_id is None
            and unlink_identity is None
            and not list_identities
        ):
            print(
                "❌ Error: No changes specified. Use --username, --password, --admin, --no-admin, --new-email, "
                "--link-proxy-id, --unlink-identity or --list-identities"
            )
            return False

        # Each step commits on its own, so a later failure leaves the earlier ones applied. The steps run from the
        # most likely to be refused (a taken proxy ID) to the least, and a failure names what was applied.
        updated_user = user
        revokes_sessions = False
        if link_proxy_id is not None:
            from invokeai.app.services.users.users_common import PROXY_PROVIDER, trim_identity_value

            linked = user_service.link_identity(user.user_id, PROXY_PROVIDER, trim_identity_value(link_proxy_id))
            applied.append(f"linked proxy ID '{linked.subject}' (identity {linked.identity_id})")
        if username is not None or password is not None or is_admin is not None or new_email is not None:
            changes = UserUpdateRequest(email=new_email, username=username, password=password, is_admin=is_admin)
            updated_user = user_service.update(user.user_id, changes)
            revokes_sessions = password is not None or new_email is not None
            applied.append("updated the account")
        if unlink_identity is not None:
            user_service.unlink_identity(user.user_id, unlink_identity)
            updated_user = user_service.get(user.user_id) or updated_user
            revokes_sessions = True
            applied.append(f"unlinked identity {unlink_identity}")

        for line in applied:
            print(f"✅ {line[0].upper()}{line[1:]}")
        if list_identities:
            identities = user_service.list_identities(user.user_id)
            if not identities:
                print("   No linked identities")
            for identity in identities:
                print(f"   {identity.identity_id}  {identity.provider}  {identity.subject}  {identity.email or ''}")
        if applied:
            print("✅ User updated successfully!")
            _print_account(updated_user)
        if revokes_sessions or is_admin is not None:
            print(_LIVE_SERVER_NOTE)
        return True

    except ValueError as e:
        print(f"❌ Error: {e}")
        _print_applied(applied)
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        _print_applied(applied)
        import traceback

        traceback.print_exc()
        return False


def _print_applied(applied: list[str]) -> None:
    if applied:
        print("   Already applied before the failure: " + "; ".join(applied) + ".")


def _move_work_cli(identifier: str, to_single_user: bool, force: bool = False) -> bool:
    """Give an administrator the work of single-user mode, or return an account's work to single-user mode."""
    from invokeai.app.services.shared.database.errors import TransientDatabaseError
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    try:
        config = _cli_config()
        db = open_migrated_database(config, InvokeAILogger.get_logger())
        user_service = UserService(db)

        user = _find_user(user_service, identifier)
        if not user:
            print(f"❌ Error: No user found with username or email '{identifier}'")
            return False
        if not to_single_user:
            return _transfer_single_user_work(user_service, user.user_id)

        if not force:
            print(
                f"This moves the work of {_login_name(user)} to the internal system account, which single-user mode lists:"
            )
            print("   projects, boards, images and videos, workflows, prompt templates, system prompts, wildcards,")
            print("   private fonts, saved interface settings and queue items. The account itself is kept.")
            confirm = input("\n⚠️  Are you sure? (yes/no): ").strip().lower()
            if confirm not in ("yes", "y"):
                print("Cancelled.")
                return False

        try:
            transfer, client_state = user_service.return_work_to_single_user(user.user_id)
        except (ValueError, TransientDatabaseError) as e:
            print(f"❌ Nothing was moved: {_failure_reason(e)}")
            return False
        print("✅ Returned the work to single-user mode. Set `multiuser: false` to use it there.")
        _print_transfer(transfer, client_state)
        return True

    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback

        traceback.print_exc()
        return False


def _read_password_from_stdin() -> str:
    """One line from standard input, decoded as UTF-8 whatever the console's code page (a BOM is dropped); typed in a
    terminal, it is not echoed."""
    if sys.stdin.isatty():
        password = getpass.getpass("New password: ")
        if getpass.getpass("Confirm password: ") != password:
            _fail("Passwords do not match")
        return password
    return sys.stdin.buffer.readline().decode("utf-8-sig").rstrip("\r\n")


def usermod() -> None:
    """Entry point for ``invoke-usermod``."""
    parser = argparse.ArgumentParser(
        description="Modify a user in the InvokeAI database",
        epilog="Without --user or --email, the script runs in interactive mode.",
    )
    _add_install_args(parser)
    parser.add_argument("--user", "-u", help=_USER_HELP)
    parser.add_argument("--email", "-e", help=_EMAIL_HELP)
    parser.add_argument("--username", "--name", "-n", dest="username", help="New username (--name is its old name)")
    parser.add_argument("--new-email", help="New email address (--user names the account); ends its sessions")
    parser.add_argument("--link-proxy-id", help="Link this sign-in proxy ID to the account")
    parser.add_argument("--unlink-identity", metavar="IDENTITY_ID", help="Unlink this identity; ends the sessions")
    parser.add_argument("--list-identities", action="store_true", help="List the account's linked identities")
    password_group = parser.add_mutually_exclusive_group()
    password_group.add_argument(
        "--password",
        "-p",
        help=(
            "New password (visible in the process list and shell history; prefer --password-stdin or interactive mode)"
        ),
    )
    password_group.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read the new password from standard input (keeps it out of the process list and shell history)",
    )

    admin_group = parser.add_mutually_exclusive_group()
    admin_group.add_argument("--admin", "-a", action="store_true", help="Grant administrator privileges")
    admin_group.add_argument("--no-admin", dest="no_admin", action="store_true", help="Remove administrator privileges")

    # Each moves work between accounts on its own, never with a change to the account itself.
    work_group = parser.add_mutually_exclusive_group()
    work_group.add_argument(
        "--transfer-single-user-work",
        action="store_true",
        help="Give this administrator the work made in single-user mode (as Transfer to me on the Users page)",
    )
    work_group.add_argument(
        "--return-to-single-user",
        action="store_true",
        help="Move this account's work to single-user mode; run it before setting multiuser: false",
    )
    parser.add_argument("--force", "-f", action="store_true", help="With --return-to-single-user: do not ask first")

    args = parser.parse_args()
    account = _account_option(parser, args)
    if args.username is not None and not args.username.strip():
        parser.error("--username cannot be blank")
    if args.new_email is not None and not args.new_email.strip():
        parser.error("--new-email cannot be blank")
    moves_work = args.transfer_single_user_work or args.return_to_single_user
    if args.password_stdin and not account:
        parser.error("--password-stdin requires --user")
    if args.force and not args.return_to_single_user:
        parser.error("--force applies only to --return-to-single-user")
    identity_change = args.new_email or args.link_proxy_id or args.unlink_identity or args.list_identities
    if identity_change and not account:
        parser.error("--new-email, --link-proxy-id, --unlink-identity and --list-identities need --user")
    if moves_work and (
        not account
        or args.username
        or args.password
        or args.password_stdin
        or args.admin
        or args.no_admin
        or identity_change
    ):
        parser.error(
            "--transfer-single-user-work and --return-to-single-user need --user and no other change to the account"
        )

    _select_install(args)

    password = args.password
    if args.password_stdin:
        try:
            password = _read_password_from_stdin()
        except UnicodeDecodeError:
            # No exception text: it would contain a byte of the password.
            print("❌ The password from standard input is not valid UTF-8.")
            sys.exit(1)
        if not password:
            print("❌ Error: No password was given on standard input")
            sys.exit(1)

    is_admin = None
    if args.admin:
        is_admin = True
    elif args.no_admin:
        is_admin = False

    if moves_work:
        success = _move_work_cli(account, args.return_to_single_user, args.force)
    elif account:
        success = _modify_user_cli(
            account,
            args.username,
            password,
            is_admin,
            new_email=args.new_email,
            link_proxy_id=args.link_proxy_id,
            unlink_identity=args.unlink_identity,
            list_identities=args.list_identities,
        )
    else:
        success = _modify_user_interactive()

    sys.exit(0 if success else 1)
