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
    "   invoke-usermod --email {email} --transfer-single-user-work"
)


def _add_user_interactive() -> bool:
    """Add a user interactively by prompting for details."""
    from invokeai.app.services.auth.password_utils import validate_password_strength
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_common import UserCreateRequest
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    print("=== Add InvokeAI User ===\n")

    email = input("Email address: ").strip()
    if not email:
        print("Error: Email is required")
        return False

    display_name = input("Display name (optional): ").strip() or None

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

        user_data = UserCreateRequest(email=email, display_name=display_name, password=password, is_admin=is_admin)
        user = user_service.create(user_data)

        print("\n✅ User created successfully!")
        print(f"   User ID: {user.user_id}")
        print(f"   Email: {user.email}")
        print(f"   Display Name: {user.display_name or '(not set)'}")
        print(f"   Admin: {'Yes' if user.is_admin else 'No'}")
        print(f"   Active: {'Yes' if user.is_active else 'No'}")
        if transfer_work and not _transfer_single_user_work(user_service, user.user_id):
            print(_TRANSFER_LATER.format(email=user.email))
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
    email: str,
    password: str,
    display_name: str | None = None,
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

        user_data = UserCreateRequest(email=email, display_name=display_name, password=password, is_admin=is_admin)
        user = user_service.create(user_data)

        print("✅ User created successfully!")
        print(f"   User ID: {user.user_id}")
        print(f"   Email: {user.email}")
        print(f"   Display Name: {user.display_name or '(not set)'}")
        print(f"   Admin: {'Yes' if user.is_admin else 'No'}")
        print(f"   Active: {'Yes' if user.is_active else 'No'}")
        if transfer_work and not _transfer_single_user_work(user_service, user.user_id):
            print(_TRANSFER_LATER.format(email=user.email))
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
    parser.add_argument("--email", "-e", help="User email address")
    parser.add_argument("--password", "-p", help="User password")
    parser.add_argument("--name", "-n", help="User display name (optional)")
    parser.add_argument("--admin", "-a", action="store_true", help="Make user an administrator")
    parser.add_argument(
        "--transfer-single-user-work",
        action="store_true",
        help="With --admin: also give the new administrator the work made in single-user mode",
    )

    args = parser.parse_args()
    if args.transfer_single_user_work and not (args.admin and args.email):
        parser.error("--transfer-single-user-work requires --admin and --email")

    if args.root:
        os.environ["INVOKEAI_ROOT"] = args.root

    if args.email or args.password:
        if not args.email or not args.password:
            print("❌ Error: Both --email and --password are required when using CLI mode")
            print("   Run without arguments for interactive mode")
            sys.exit(1)
        success = _add_user_cli(args.email, args.password, args.name, args.admin, args.transfer_single_user_work)
    else:
        success = _add_user_interactive()

    sys.exit(0 if success else 1)


# ---------------------------------------------------------------------------
# userdel
# ---------------------------------------------------------------------------


def _delete_user_interactive() -> bool:
    """Delete a user interactively by prompting for email."""
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    print("=== Delete InvokeAI User ===\n")

    email = input("Email address of user to delete: ").strip()
    if not email:
        print("Error: Email is required")
        return False

    try:
        config = _cli_config()
        logger = InvokeAILogger.get_logger(config=config)
        db = open_migrated_database(config, logger)
        user_service = UserService(db)

        user = user_service.get_by_email(email)
        if not user:
            print(f"\n❌ Error: No user found with email '{email}'")
            return False

        print("\nUser to delete:")
        print(f"   User ID: {user.user_id}")
        print(f"   Email: {user.email}")
        print(f"   Display Name: {user.display_name or '(not set)'}")
        print(f"   Admin: {'Yes' if user.is_admin else 'No'}")
        print(f"   Active: {'Yes' if user.is_active else 'No'}")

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


def _delete_user_cli(email: str, force: bool = False) -> bool:
    """Delete a user via CLI arguments."""
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    try:
        config = _cli_config()
        logger = InvokeAILogger.get_logger(config=config)
        db = open_migrated_database(config, logger)
        user_service = UserService(db)

        user = user_service.get_by_email(email)
        if not user:
            print(f"❌ Error: No user found with email '{email}'")
            return False

        if not force:
            print("User to delete:")
            print(f"   User ID: {user.user_id}")
            print(f"   Email: {user.email}")
            print(f"   Display Name: {user.display_name or '(not set)'}")
            print(f"   Admin: {'Yes' if user.is_admin else 'No'}")
            print(f"   Active: {'Yes' if user.is_active else 'No'}")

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
    parser.add_argument("--email", "-e", help="User email address")
    parser.add_argument("--force", "-f", action="store_true", help="Delete without confirmation prompt")

    args = parser.parse_args()

    if args.root:
        os.environ["INVOKEAI_ROOT"] = args.root

    if args.email:
        success = _delete_user_cli(args.email, args.force)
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
        print(f"{'User ID':<36} {'Email':<30} {'Display Name':<20} {'Admin':<8} {'Active':<8}")
        print("-" * 108)

        for user in users:
            user_id = user.user_id
            email = user.email[:29] if len(user.email) > 29 else user.email
            raw_name = user.display_name or ""
            name = raw_name[:19] if len(raw_name) > 19 else raw_name
            is_admin = "Yes" if user.is_admin else "No"
            is_active = "Yes" if user.is_active else "No"
            print(f"{user_id:<36} {email:<30} {name:<20} {is_admin:<8} {is_active:<8}")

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
                "email": user.email,
                "name": user.display_name,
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

    email = input("Email address of user to modify: ").strip()
    if not email:
        print("Error: Email is required")
        return False

    try:
        config = _cli_config()
        db = open_migrated_database(config, InvokeAILogger.get_logger())
        user_service = UserService(db)

        user = user_service.get_by_email(email)
        if not user:
            print(f"\n❌ Error: No user found with email '{email}'")
            return False

        print("\nCurrent user details:")
        print(f"   User ID: {user.user_id}")
        print(f"   Email: {user.email}")
        print(f"   Display Name: {user.display_name or '(not set)'}")
        print(f"   Admin: {'Yes' if user.is_admin else 'No'}")
        print(f"   Active: {'Yes' if user.is_active else 'No'}")

        print("\n--- What would you like to change? (leave blank to keep current value) ---\n")

        new_name = input(f"New display name [{user.display_name or '(not set)'}]: ").strip()
        display_name = new_name if new_name else None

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

        if display_name is None and password is None and is_admin is None:
            print("\nNo changes requested. User not modified.")
            return True

        changes = UserUpdateRequest(display_name=display_name, password=password, is_admin=is_admin)
        updated_user = user_service.update(user.user_id, changes)

        print("\n✅ User updated successfully!")
        print(f"   User ID: {updated_user.user_id}")
        print(f"   Email: {updated_user.email}")
        print(f"   Display Name: {updated_user.display_name or '(not set)'}")
        print(f"   Admin: {'Yes' if updated_user.is_admin else 'No'}")
        print(f"   Active: {'Yes' if updated_user.is_active else 'No'}")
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
    email: str,
    display_name: str | None = None,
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

        user = user_service.get_by_email(email)
        if not user:
            print(f"❌ Error: No user found with email '{email}'")
            return False

        if (
            display_name is None
            and password is None
            and is_admin is None
            and new_email is None
            and link_proxy_id is None
            and unlink_identity is None
            and not list_identities
        ):
            print(
                "❌ Error: No changes specified. Use --name, --password, --admin, --no-admin, --new-email, "
                "--link-proxy-id, --unlink-identity or --list-identities"
            )
            return False

        # Each step commits on its own, so a later failure leaves the earlier ones applied. The steps run from the
        # most likely to be refused (a taken proxy ID) to the least, and a failure names what was applied.
        updated_user = user
        revokes_sessions = False
        if link_proxy_id is not None:
            from invokeai.app.services.users.users_common import PROXY_PROVIDER

            linked = user_service.link_identity(user.user_id, PROXY_PROVIDER, link_proxy_id.strip())
            applied.append(f"linked proxy ID '{linked.subject}' (identity {linked.identity_id})")
        if display_name is not None or password is not None or is_admin is not None or new_email is not None:
            changes = UserUpdateRequest(
                email=new_email, display_name=display_name, password=password, is_admin=is_admin
            )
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
            print(f"   User ID: {updated_user.user_id}")
            print(f"   Email: {updated_user.email}")
            print(f"   Display Name: {updated_user.display_name or '(not set)'}")
            print(f"   Admin: {'Yes' if updated_user.is_admin else 'No'}")
            print(f"   Active: {'Yes' if updated_user.is_active else 'No'}")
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


def _move_work_cli(email: str, to_single_user: bool, force: bool = False) -> bool:
    """Give an administrator the work of single-user mode, or return an account's work to single-user mode."""
    from invokeai.app.services.shared.database.errors import TransientDatabaseError
    from invokeai.app.services.shared.database.startup import open_migrated_database
    from invokeai.app.services.users.users_default import UserService
    from invokeai.backend.util.logging import InvokeAILogger

    try:
        config = _cli_config()
        db = open_migrated_database(config, InvokeAILogger.get_logger())
        user_service = UserService(db)

        user = user_service.get_by_email(email)
        if not user:
            print(f"❌ Error: No user found with email '{email}'")
            return False
        if not to_single_user:
            return _transfer_single_user_work(user_service, user.user_id)

        if not force:
            print(f"This moves the work of {user.email} to the internal system account, which single-user mode lists:")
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
    parser.add_argument("--email", "-e", help="User email address")
    parser.add_argument("--name", "-n", help="New display name")
    parser.add_argument("--password", "-p", help="New password")
    parser.add_argument("--new-email", help="New email address (--email names the account); ends its sessions")
    parser.add_argument("--link-proxy-id", help="Link this sign-in proxy ID to the account")
    parser.add_argument("--unlink-identity", metavar="IDENTITY_ID", help="Unlink this identity; ends the sessions")
    parser.add_argument("--list-identities", action="store_true", help="List the account's linked identities")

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
    moves_work = args.transfer_single_user_work or args.return_to_single_user
    if args.force and not args.return_to_single_user:
        parser.error("--force applies only to --return-to-single-user")
    identity_change = args.new_email or args.link_proxy_id or args.unlink_identity or args.list_identities
    if identity_change and not args.email:
        parser.error("--new-email, --link-proxy-id, --unlink-identity and --list-identities need --email")
    if moves_work and (not args.email or args.name or args.password or args.admin or args.no_admin or identity_change):
        parser.error(
            "--transfer-single-user-work and --return-to-single-user need --email and no other change to the account"
        )

    if args.root:
        os.environ["INVOKEAI_ROOT"] = args.root

    is_admin = None
    if args.admin:
        is_admin = True
    elif args.no_admin:
        is_admin = False

    if moves_work:
        success = _move_work_cli(args.email, args.return_to_single_user, args.force)
    elif args.email:
        success = _modify_user_cli(
            args.email,
            args.name,
            args.password,
            is_admin,
            new_email=args.new_email,
            link_proxy_id=args.link_proxy_id,
            unlink_identity=args.unlink_identity,
            list_identities=args.list_identities,
        )
    else:
        success = _modify_user_interactive()

    sys.exit(0 if success else 1)
