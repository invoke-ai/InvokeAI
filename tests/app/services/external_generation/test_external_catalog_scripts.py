"""The shipped catalog files, the JSON Schema exported for the online catalog repository, and the release sync script."""

import json
import sys
from pathlib import Path

import pytest

from invokeai.app.services.external_generation.external_catalog import _TOP_LEVEL_KEYS, BUNDLED_CATALOG_DIR
from invokeai.app.services.external_generation.external_catalog_schema import CatalogFile
from scripts import export_external_catalog_schema, sync_external_catalog
from tests.app.conftest import OnlineCatalogServer


@pytest.mark.parametrize("path", sorted(BUNDLED_CATALOG_DIR.glob("*.json")), ids=lambda path: path.name)
def test_every_shipped_file_has_a_revision_and_follows_the_strict_file_format(path: Path) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))

    assert document["revision"] >= 1
    CatalogFile.model_validate(document)


def test_the_exported_schema_describes_what_the_loader_accepts_at_the_top_level() -> None:
    schema = export_external_catalog_schema.build_schema()

    assert set(schema["properties"]) == _TOP_LEVEL_KEYS  # type: ignore[arg-type]
    assert schema["additionalProperties"] is False
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["required"] == ["schema_version", "models"]


def test_the_export_script_writes_the_schema_to_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "schemas" / "x.json"
    target.parent.mkdir()
    monkeypatch.setattr(sys, "argv", ["export", "--output", str(target)])

    export_external_catalog_schema.main()

    assert json.loads(target.read_text(encoding="utf-8")) == export_external_catalog_schema.build_schema()


@pytest.fixture
def shipped(tmp_path: Path, online_catalog: OnlineCatalogServer) -> Path:
    directory = tmp_path / "shipped"
    directory.mkdir()
    (directory / "alpha.json").write_text(json.dumps(online_catalog.doc("alpha")), encoding="utf-8")
    (directory / "old.json").write_text(json.dumps(online_catalog.doc("old")), encoding="utf-8")
    return directory


def test_the_sync_script_adds_updates_and_keeps_files_and_prints_what_changed(
    shipped: Path, online_catalog: OnlineCatalogServer, capsys: pytest.CaptureFixture[str]
) -> None:
    online_catalog.add_file("alpha.json", online_catalog.doc("alpha", ("m1", "m2"), revision=2))
    online_catalog.add_file("beta.json", online_catalog.doc("beta"))

    assert sync_external_catalog.sync(online_catalog.url, shipped, dry_run=False) is True

    output = capsys.readouterr().out
    assert "updated   alpha.json (revision 1 -> 2)" in output
    assert "added     beta.json (revision 1)" in output
    assert "kept      old.json" in output
    assert json.loads((shipped / "alpha.json").read_text(encoding="utf-8"))["revision"] == 2
    assert (shipped / "beta.json").is_file() and (shipped / "old.json").is_file()


def test_the_sync_script_writes_nothing_on_a_dry_run(shipped: Path, online_catalog: OnlineCatalogServer) -> None:
    online_catalog.add_file("alpha.json", online_catalog.doc("alpha", revision=2))
    online_catalog.add_file("beta.json", online_catalog.doc("beta"))
    before = (shipped / "alpha.json").read_bytes()

    assert sync_external_catalog.sync(online_catalog.url, shipped, dry_run=True) is True

    assert (shipped / "alpha.json").read_bytes() == before and not (shipped / "beta.json").exists()


def test_the_sync_script_leaves_an_unchanged_file_alone_even_with_other_line_endings(
    shipped: Path, online_catalog: OnlineCatalogServer, capsys: pytest.CaptureFixture[str]
) -> None:
    document = online_catalog.doc("alpha")
    online_catalog.add_file("alpha.json", document)
    crlf = json.dumps(document, indent=2).replace("\n", "\r\n").encode("utf-8")
    (shipped / "alpha.json").write_bytes(crlf)

    sync_external_catalog.sync(online_catalog.url, shipped, dry_run=False)

    assert "unchanged alpha.json" in capsys.readouterr().out
    assert (shipped / "alpha.json").read_bytes() == crlf


@pytest.mark.parametrize("online_revision", [1, 0])
def test_the_sync_script_refuses_a_lower_revision_or_new_content_without_a_new_revision(
    shipped: Path, online_catalog: OnlineCatalogServer, capsys: pytest.CaptureFixture[str], online_revision: int
) -> None:
    # The shipped file is at revision 3; the online file says 1 (lower), or has other content at the same revision.
    (shipped / "alpha.json").write_text(json.dumps(online_catalog.doc("alpha", revision=3)), encoding="utf-8")
    document = online_catalog.doc("alpha", ("m1", "m2"), revision=3 if online_revision == 0 else 1)
    online_catalog.add_file("alpha.json", document)
    before = (shipped / "alpha.json").read_bytes()

    assert sync_external_catalog.sync(online_catalog.url, shipped, dry_run=False) is False

    assert "refused   alpha.json" in capsys.readouterr().out
    assert (shipped / "alpha.json").read_bytes() == before


def test_the_sync_script_refuses_an_invalid_file_and_one_that_does_not_match_its_hash(
    shipped: Path, online_catalog: OnlineCatalogServer, capsys: pytest.CaptureFixture[str]
) -> None:
    online_catalog.add_file("beta.json", online_catalog.doc("beta", base_url="http://api.example.com"))
    online_catalog.add_file("gamma.json", online_catalog.doc("gamma"))
    online_catalog.serve("/providers/gamma.json", b'{"tampered": true}')
    online_catalog.add_file("alpha.json", online_catalog.doc("alpha", ("m1", "m2"), revision=2))

    assert sync_external_catalog.sync(online_catalog.url, shipped, dry_run=False) is False

    output = capsys.readouterr().out
    assert "refused   beta.json" in output and "refused   gamma.json" in output
    assert "Nothing was written" in output
    assert not (shipped / "beta.json").exists() and not (shipped / "gamma.json").exists()
    # The good file is not written either: a refusal never leaves a half-synced tree.
    assert json.loads((shipped / "alpha.json").read_text(encoding="utf-8"))["revision"] == 1


def test_the_sync_script_skips_files_for_a_newer_invoke_without_failing_and_still_writes_the_rest(
    shipped: Path, online_catalog: OnlineCatalogServer, capsys: pytest.CaptureFixture[str]
) -> None:
    online_catalog.add_file("alpha.json", online_catalog.doc("alpha", ("m1", "m2"), revision=2))
    online_catalog.add_file("future.json", online_catalog.doc("future"), min_invoke_version="99.0.0")
    online_catalog.add_file("format.json", online_catalog.doc("format"), schema_version=3)

    assert sync_external_catalog.sync(online_catalog.url, shipped, dry_run=False) is True

    output = capsys.readouterr().out
    assert "skipped   future.json: needs Invoke 99.0.0" in output and "skipped   format.json" in output
    assert [request for request, _ in online_catalog.requests if "future" in request or "format" in request] == []
    assert not (shipped / "future.json").exists() and not (shipped / "format.json").exists()
    assert json.loads((shipped / "alpha.json").read_text(encoding="utf-8"))["revision"] == 2


def test_the_sync_script_refuses_two_files_that_define_one_provider_and_a_bad_index_entry(
    shipped: Path, online_catalog: OnlineCatalogServer, capsys: pytest.CaptureFixture[str]
) -> None:
    online_catalog.add_file("acme-x.json", online_catalog.doc("acme-x"))
    online_catalog.add_file("acme_x.json", online_catalog.doc("acme_x"))
    online_catalog.add_file("bad.json", online_catalog.doc("bad"), min_invoke_version="latest")

    assert sync_external_catalog.sync(online_catalog.url, shipped, dry_run=False) is False

    output = capsys.readouterr().out
    assert "refused   acme_x.json" in output and "refused   bad.json: index entry" in output
    assert not (shipped / "acme-x.json").exists()
