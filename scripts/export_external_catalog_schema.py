"""Write the JSON Schema of an external provider file (`invokeai/app/services/external_generation/catalog/*.json`).

The online catalog repository keeps one schema per Invoke version in `schemas/<invoke-version>.json` and validates its
provider files against all of them. Run this on the Invoke release the schema is for:

    uv run python scripts/export_external_catalog_schema.py > schemas/$(python -c "from invokeai.version import __version__ as v; print(v)").json

Pass `--output PATH` to write a file instead of standard output. Editors use it through a file's `"$schema"` key.
"""

import argparse
import json
import sys
from pathlib import Path

from invokeai.app.services.external_generation.external_catalog_schema import CatalogFile
from invokeai.version import __version__


def build_schema() -> dict[str, object]:
    schema = CatalogFile.model_json_schema(by_alias=True)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **schema,
        "title": f"Invoke external models provider file (Invoke {__version__})",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="Write the schema to this file instead of standard output")
    args = parser.parse_args()
    text = json.dumps(build_schema(), indent=2) + "\n"
    if args.output is None:
        sys.stdout.write(text)
    else:
        args.output.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote the schema for Invoke {__version__} to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
