"""Move selected workflows and models between local Invoke installations."""

import argparse
import getpass
import shutil
import tempfile
import warnings
from pathlib import Path
from zipfile import BadZipFile, LargeZipFile

if __package__:
    from invokeai.app.util.transfer import transfer_archive, transfer_invoke
else:
    # A standalone zipapp has these modules at its root.
    import transfer_archive
    import transfer_invoke


def _plain(text: str) -> str:
    # Names and server messages may contain terminal controls, including newlines and bidi overrides.
    return "".join(char if char.isprintable() else "?" for char in text)


def report(text: str) -> None:
    print("  " + _plain(text), flush=True)


def _size(count: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if count < 1024:
            return f"{count:,.1f} {unit}"
        count /= 1024
    return f"{count:,.1f} TiB"


def _label(item: dict) -> str:
    if item["kind"] == "workflow":
        name = item["name"].strip() or "(untitled)"
        return _plain(f"Workflow  {name}  |  {item['origin']}  |  {item['source_id'][-8:]}")
    size = f"  |  {_size(item['size'])}" if item.get("size") else ""
    return _plain(f"Model     {item['name']}  |  {item['base']} {item['type']}{size}")


def _toggle(command: str, matches: list[int]) -> set[int]:
    indexes = set()
    for part in command.split(","):
        first, sep, last = part.partition("-")
        start, end = int(first), int(last if sep else first)
        if not 1 <= start <= end <= len(matches):
            raise ValueError
        indexes.update(matches[start - 1 : end])
    return indexes


def select_items(items: list[dict]) -> list[dict]:
    if not items:
        print("No eligible workflows or models found.")
        return []
    labels = [_label(item) for item in items]
    chosen: set[int] = set()
    matches = list(range(len(items)))
    query = ""
    offset = 0
    per_page = max(1, min(15, shutil.get_terminal_size().lines - 9))

    while True:
        end = min(offset + per_page, len(matches))
        section = f"{offset + 1}-{end} of {len(matches)}" if matches else "No matches"
        print(f"\n  {section}  |  {len(chosen)} selected" + (f"  |  Filter  {query}" if query else ""))
        width = max(20, shutil.get_terminal_size().columns - 13)
        for number, index in enumerate(matches[offset:end], offset + 1):
            label = labels[index]
            if len(label) > width:
                label = label[: width - 3] + "..."
            print(f"  [{'x' if index in chosen else ' '}] {number:>4}  {label}")
        print("\n  1,3-6 toggle    /text filter    / reset filter    n/p next/previous")
        print("  all mark all matches    clear deselect all    Enter review    q quit")
        command = input("  Select > ").strip().casefold()
        if command == "q":
            return []
        if command == "":
            if chosen:
                return [items[index] for index in sorted(chosen)]
            print("Select at least one item to continue.")
        elif command.startswith("/"):
            query = _plain(command[1:].strip())
            matches = [i for i, label in enumerate(labels) if query in label.casefold()]
            offset = 0
        elif command == "n":
            if end < len(matches):
                offset = end
        elif command == "p":
            offset = max(0, offset - per_page)
        elif command == "all":
            chosen.update(matches)
        elif command == "clear":
            chosen.clear()
        else:
            try:
                chosen.symmetric_difference_update(_toggle(command, matches))
            except ValueError:
                print("Enter numbers from the filtered list, e.g. 1,3-6.")


def _connect() -> transfer_invoke.Client:
    choice = input("  Local Invoke port [9090] > ").strip() or "9090"
    if not choice.isdecimal() or not 1 <= int(choice) <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    port = int(choice)
    client = transfer_invoke.Client(port)
    status = client.get("/api/v1/auth/status")
    if not isinstance(status, dict) or not all(
        isinstance(status.get(key), bool) for key in ("setup_required", "multiuser_enabled")
    ):
        raise ValueError("Unrecognized Invoke server. Check the local port.")
    if status["setup_required"]:
        raise ValueError("Finish setting up Invoke before transferring files.")
    if status["multiuser_enabled"]:
        identifier = input("  Username or email > ").strip()
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            client.login(identifier, getpass.getpass("  Password > "))
    report(f"Connected to 127.0.0.1:{port} as {client.user_id}")
    return client


def _include(question: str) -> bool:
    return input(f"  {question} [y/N] > ").strip().casefold() in ("y", "yes")


def _choose_related(client: transfer_invoke.Client, prepared: list[dict], catalog: list[dict]) -> list[dict]:
    if not any(item["kind"] == "workflow" for item in prepared):
        return []
    workflows = transfer_invoke.has_nested_workflows(prepared) and _include(
        "Include nested saved workflows recursively?"
    )
    models = client.is_admin and _include("Include models used by these workflows and the saved workflows they call?")
    if not workflows and not models:
        return []
    return transfer_invoke.related_items(
        client, prepared, catalog, report, include_workflows=workflows, include_models=models
    )


def _import(
    client: transfer_invoke.Client,
    path: Path,
    items: list[dict],
    plan: transfer_invoke.ImportPlan,
    manifest: list[dict],
) -> None:
    payloads = [item for item in items if item["kind"] == "workflow"]
    parent = None
    if plan.installs:
        payloads.extend(model for model, _ in plan.installs)
        parent = transfer_invoke.models_directory(client, for_staging=True).parent
    stage = Path(tempfile.mkdtemp(prefix="invoke-transfer-", dir=parent))
    pending = False
    try:
        transfer_archive.stage_archive(path, payloads, stage, report)
        transfer_invoke.apply_import(client, items, plan, report, manifest)
    except transfer_invoke.InstallPendingError:
        pending = True
        report(f"Staging retained at {stage}")
        print("  Check the install in Invoke before removing this folder or retrying.")
        raise
    finally:
        if not pending:
            shutil.rmtree(stage)


def main() -> int:
    argparse.ArgumentParser(
        prog="invoke-transfer",
        description=__doc__,
        epilog="Start Invoke locally, then run this tool on each machine. Choose E to export or I to import.",
    ).parse_args()
    print("\n  INVOKE TRANSFER    /    Workflows and models\n")
    print("  [E] Export to ZIP    [I] Import from ZIP    [Q] Quit")
    importing = False
    try:
        while (action := input("  Action > ").strip().casefold()) not in ("e", "export", "i", "import", "q"):
            print("  Enter E, I or Q.")
        if action == "q":
            return 0
        export = action.startswith("e")
        client = _connect()
        filename = input("  ZIP path [invoke-transfer.zip] > ").strip() or "invoke-transfer.zip"
        path = Path(filename).expanduser().absolute()
        if export and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"Choose a new ZIP path. {path} already exists.")
        catalog = transfer_invoke.catalog(client, report) if export else transfer_archive.read_archive(path)
        items = select_items(catalog)
        if not items:
            return 0
        manual_count = len(items)
        if export:
            items = transfer_archive.preflight_export(
                path, transfer_invoke.prepare_export(client, items, report), report
            )
            if not items:
                print("No valid items to export.")
                return 0
            manual_count = len(items)
            items.extend(transfer_archive.preflight_export(path, _choose_related(client, items, catalog), report))

        print(f"\n  Review {'export' if export else 'import'}  |  {len(items)} selected")
        report(str(path))
        for index, item in enumerate(items):
            if index == manual_count:
                print(f"  Added from workflow references  |  {len(items) - manual_count}")
            report(_label(item))
            if export and item["kind"] == "model":
                report(f"          {item['path']}")
        print("\n  Media and custom nodes are not included.")
        plan = None if export else transfer_invoke.plan_import(client, items, catalog)
        if plan is None:
            size = sum(item.get("size", 0) for item in items if item["kind"] == "model")
            print("  The ZIP is unencrypted. Check workflows for sensitive inputs.")
        else:
            for line in plan.messages:
                report(line)
            if not plan.installs and not plan.posts:
                print("  Everything selected is already present. No changes made.")
                return 0
            size = sum(model["size"] for model, _ in plan.installs)
            print("  Import only ZIPs you trust. Models install server-wide before library copies.")
            print("  In multiuser mode, workflow copies are private. Completed imports remain on failure.")
        if size:
            print(f"  Model data to transfer  {_size(size)}")
        if input("  Type yes to continue [cancel] > ").strip().casefold() != "yes":
            print("  Cancelled. No changes made.")
            return 0
        if plan is None:
            transfer_archive.write_archive(path, items, report)
            report(f"ZIP created at {path}")
        else:
            importing = True
            _import(client, path, items, plan, catalog)
            print("  Import complete.")
        return 0
    except (EOFError, KeyboardInterrupt):
        print("\n  Cancelled.")
        code = 130
    except getpass.GetPassWarning:
        print("  Run in an interactive terminal that can hide the password.")
        return 1
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, UnicodeError):
        print("  Transfer stopped. Unexpected response from Invoke.")
        code = 1
    except (OSError, ValueError, RuntimeError, BadZipFile, LargeZipFile) as error:
        report(f"Transfer stopped. {error}")
        code = 1
    if importing:
        print("  Check Invoke before retrying. Completed items are kept.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
