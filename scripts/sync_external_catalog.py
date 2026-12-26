"""Pull the online catalog of external models into the files Invoke ships.

Run it before each Invoke release, from the repository root:

    uv run python scripts/sync_external_catalog.py

It reads `index.json` and every file it lists from the online catalog, verifies each file's SHA-256 and validates it
with the loader Invoke uses, then writes the files into `invokeai/app/services/external_generation/catalog/`, so the
release ships the catalog as it is today. It never lowers a revision: a file whose revision is not above the one in the
repository (or that differs at the same revision) is refused, nothing is written, and the script exits with status 1. A
file that needs a newer Invoke than this one (`min_invoke_version`, or a newer `schema_version`) is skipped and reported,
and does not fail the run. Files the online catalog does not list are kept and reported; delete one by hand when it
should no longer ship. Review the changes with `git diff`.

    --url URL    the catalog's base URL (default: `external_models_catalog_url`)
    --dry-run    report what would change and write nothing
"""

import argparse
import sys
from pathlib import Path

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.external_generation.external_catalog import BUNDLED_CATALOG_DIR
from invokeai.app.services.external_generation.external_catalog_folder import bundled_providers, file_revision
from invokeai.app.services.external_generation.external_catalog_index import CatalogFetchError
from invokeai.app.services.external_generation.external_catalog_online import (
    OnlineFileInvalid,
    fetch_file,
    fetch_index,
    online_applicability,
    validate_online_file,
)
from invokeai.backend.util.logging import InvokeAILogger


def sync(url: str, destination: Path, dry_run: bool) -> bool:
    """Returns False when a file was refused. Nothing is written then, so a refusal never leaves a half-synced tree."""
    logger = InvokeAILogger.get_logger("sync_external_catalog")
    index = fetch_index(url)
    providers = bundled_providers(destination)
    ok = True
    writes: dict[Path, bytes] = {}
    for name, problem in index.broken.items():
        print(f"refused   {name}: {problem}")
        ok = False
    for entry in index.files:
        target = destination / entry.name
        if online_applicability(entry, 0) == "blocked":
            # Meant for a newer Invoke: this release neither ships it nor counts it as a problem.
            print(f"skipped   {entry.name}: needs Invoke {entry.min_invoke_version or 'with a newer file format'}")
            continue
        try:
            data = fetch_file(url, entry)
            # Later files are checked against the providers of the earlier ones, so two files cannot share an ID.
            providers[entry.name] = validate_online_file(data, entry, providers, None, logger)
        except (CatalogFetchError, OnlineFileInvalid) as exc:
            print(f"refused   {entry.name}: {exc}")
            ok = False
            continue
        existing = target.read_bytes() if target.exists() else None
        if existing is None:
            print(f"added     {entry.name} (revision {entry.revision})")
        elif existing.replace(b"\r\n", b"\n") == data:
            print(f"unchanged {entry.name} (revision {entry.revision})")
            continue
        else:
            local = file_revision(existing) or 0
            if entry.revision <= local:
                print(f"refused   {entry.name}: online revision {entry.revision} is not above the repository's {local}")
                ok = False
                continue
            print(f"updated   {entry.name} (revision {local} -> {entry.revision})")
        writes[target] = data
    listed = {entry.name for entry in index.files} | set(index.broken)
    for name in sorted(set(bundled_providers(destination)) - listed):
        print(f"kept      {name}: the online catalog does not list it")
    if not ok:
        print("Nothing was written: fix the refused files in the online catalog first.")
    elif not dry_run:
        for target, data in writes.items():
            target.write_bytes(data)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=InvokeAIAppConfig.model_fields["external_models_catalog_url"].default)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    url = args.url.rstrip("/") + "/"
    try:
        ok = sync(url, BUNDLED_CATALOG_DIR, args.dry_run)
    except CatalogFetchError as exc:
        sys.exit(f"cannot read the online catalog: {exc}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
