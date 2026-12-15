"""User management command entry points for InvokeAI.

These functions are registered as console scripts in pyproject.toml and can be
called from the command line after installing the package:

    invoke-useradd   -- add a user
    invoke-userdel   -- delete a user
    invoke-userlist  -- list users
    invoke-usermod   -- modify a user
"""

import argparse
import getpass
import json
import os
import sys
from typing import Any

_root_help = (
    "Path to the InvokeAI root directory. If omitted, the root is resolved in this order: "
    "the $INVOKEAI_ROOT environment variable, the active virtual environment's parent directory, "
    "or $HOME/invokeai."
)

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


def _cli_config() -> Any:
    """The install's config, from the environment and its `invokeai.yaml` as the app reads them: where its database
    is (`db_dir`, `db_url`), and its other paths."""
    from invokeai.app.services.config import get_config
    from invokeai.app.services.config.config_default import load_config_from_root

    return load_config_from_root(get_config().root_path)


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


def _add_user_interactive() -> bool:
    """Add a user interactively by prompting for details."""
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

    is_admin_input = input("Make this user an administrator? (y/N): ").strip().lower()
    is_admin = is_admin_input in ("y", "yes")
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
        epilog="If no arguments are provided, the script will run in interactive mode.",
    )
    parser.add_argument("--root", "-r", help=_root_help)
    parser.add_argument("--username", "--name", "-n", dest="username", help="Username (--name is its old name)")
    parser.add_argument("--email", "-e", help="User email address (optional if there is a username)")
    parser.add_argument("--password", "-p", help="User password")
    parser.add_argument("--admin", "-a", action="store_true", help="Make user an administrator")
    parser.add_argument(
        "--transfer-single-user-work",
        action="store_true",
        help="With --admin: also give the new administrator the work made in single-user mode",
    )

    args = parser.parse_args()
    if args.transfer_single_user_work and not (args.admin and (args.username or args.email)):
        parser.error("--transfer-single-user-work requires --admin and --username or --email")

    if args.root:
        os.environ["INVOKEAI_ROOT"] = args.root

    if args.email or args.username or args.password:
        if not (args.email or args.username) or not args.password:
            print("❌ Error: --password and --username or --email are required when using CLI mode")
            print("   Run without arguments for interactive mode")
            sys.exit(1)
        success = _add_user_cli(args.email, args.password, args.username, args.admin, args.transfer_single_user_work)
    else:
        success = _add_user_interactive()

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
        epilog="If no arguments are provided, the script will run in interactive mode.",
    )
    parser.add_argument("--root", "-r", help=_root_help)
    parser.add_argument("--user", "-u", help=_USER_HELP)
    parser.add_argument("--email", "-e", help=_EMAIL_HELP)
    parser.add_argument("--force", "-f", action="store_true", help="Delete without confirmation prompt")

    args = parser.parse_args()
    account = _account_option(parser, args)

    if args.root:
        os.environ["INVOKEAI_ROOT"] = args.root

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

    config = _cli_config()
    logger = InvokeAILogger.get_logger(config=config)
    try:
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


def _list_users_json() -> bool:
    """List all users in JSON format."""
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    config = _cli_config()
    logger = InvokeAILogger.get_logger(config=config)
    try:
        db = open_migrated_database(config, logger)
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
        print(f'{{"error": "{e}"}}', file=sys.stderr)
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
        """,
    )
    parser.add_argument("--root", "-r", help=_root_help)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output users in JSON format instead of table",
    )

    args = parser.parse_args()

    if args.root:
        os.environ["INVOKEAI_ROOT"] = args.root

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

    try:
        config = _cli_config()
        db = open_migrated_database(config, InvokeAILogger.get_logger())
        user_service = UserService(db)

        user = _find_user(user_service, identifier)
        if not user:
            print(f"❌ Error: No user found with username or email '{identifier}'")
            return False

        if username is None and password is None and is_admin is None:
            print("❌ Error: No changes specified. Use --username, --password, --admin, or --no-admin")
            return False

        changes = UserUpdateRequest(username=username, password=password, is_admin=is_admin)
        updated_user = user_service.update(user.user_id, changes)

        print("✅ User updated successfully!")
        _print_account(updated_user)
        if password is not None or is_admin is not None:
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


def usermod() -> None:
    """Entry point for ``invoke-usermod``."""
    parser = argparse.ArgumentParser(
        description="Modify a user in the InvokeAI database",
        epilog="If no arguments are provided, the script will run in interactive mode.",
    )
    parser.add_argument("--root", "-r", help=_root_help)
    parser.add_argument("--user", "-u", help=_USER_HELP)
    parser.add_argument("--email", "-e", help=_EMAIL_HELP)
    parser.add_argument("--username", "--name", "-n", dest="username", help="New username (--name is its old name)")
    parser.add_argument("--password", "-p", help="New password")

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
    moves_work = args.transfer_single_user_work or args.return_to_single_user
    if args.force and not args.return_to_single_user:
        parser.error("--force applies only to --return-to-single-user")
    if moves_work and (not account or args.username or args.password or args.admin or args.no_admin):
        parser.error(
            "--transfer-single-user-work and --return-to-single-user need --user and no other change to the account"
        )

    if args.root:
        os.environ["INVOKEAI_ROOT"] = args.root

    is_admin = None
    if args.admin:
        is_admin = True
    elif args.no_admin:
        is_admin = False

    if moves_work:
        success = _move_work_cli(account, args.return_to_single_user, args.force)
    elif account:
        success = _modify_user_cli(account, args.username, args.password, is_admin)
    else:
        success = _modify_user_interactive()

    sys.exit(0 if success else 1)
