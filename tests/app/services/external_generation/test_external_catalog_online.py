"""The online catalog of external models: checking it, the status of each file, and applying updates to the folder."""

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.external_generation import external_catalog_online as online
from invokeai.app.services.external_generation.external_catalog import ExternalCatalog
from invokeai.app.services.external_generation.external_catalog_folder import (
    MANIFEST_NAME,
    ManifestUnreadable,
    catalog_file_states,
    forget_online_file,
    install_official_file,
    load_external_catalog,
    official_providers,
    sync_official_catalog_files,
)
from invokeai.app.services.external_generation.external_catalog_index import (
    CACHE_NAME,
    MAX_FILES,
    CatalogFetchError,
    OnlineCatalogCache,
    parse_index,
    read_online_cache,
)
from tests.app.conftest import OnlineCatalogServer

LOGGER = logging.getLogger("test")


@dataclass
class Env:
    server: OnlineCatalogServer
    bundled: Path
    config: InvokeAIAppConfig

    @property
    def folder(self) -> Path:
        return self.config.external_models_path

    def read(self, name: str) -> dict[str, Any]:
        return json.loads((self.folder / name).read_text(encoding="utf-8"))

    def check(self) -> OnlineCatalogCache:
        return online.check_online_catalog(self.folder, self.server.url, LOGGER)

    def apply(
        self,
        files: list[str] | None = None,
        overwrite: tuple[str, ...] = (),
        version: str = "7.1.0",
        has_credentials: Any = None,
    ) -> dict[str, online.UpdateResult]:
        # The catalog that is live: loaded from the folder as it is, without the startup sync.
        catalog = ExternalCatalog.load(self.folder, LOGGER, version)
        results = online.apply_catalog_updates(
            self.folder, self.bundled, self.server.url, LOGGER, catalog, files, overwrite, version, has_credentials
        )
        return {result.name: result for result in results}

    def ship(self, name: str, doc: dict[str, Any]) -> None:
        """A newer Invoke ships this file (the folder is not synced)."""
        (self.bundled / name).write_text(json.dumps(doc), encoding="utf-8")

    def edit(self, name: str, description: str = "mine") -> None:
        document = self.read(name)
        document["models"][0]["description"] = description
        (self.folder / name).write_text(json.dumps(document), encoding="utf-8")

    def rows(self, version: str = "7.1.0") -> dict[str, online.CatalogFileRow]:
        cache = read_online_cache(self.folder, self.server.url)
        states = catalog_file_states(self.bundled, self.folder, LOGGER)
        return {
            row.name: row
            for row in online.file_rows(
                states, cache.index if cache else None, set(), version, catalog_url=self.server.url
            )
        }

    def manifest(self) -> dict[str, Any]:
        return json.loads((self.folder / MANIFEST_NAME).read_text(encoding="utf-8"))["files"]


@pytest.fixture
def env(tmp_path: Path, online_catalog: OnlineCatalogServer) -> Env:
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    for provider_id in ("alpha", "beta"):
        (bundled / f"{provider_id}.json").write_text(json.dumps(online_catalog.doc(provider_id)), encoding="utf-8")
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    sync_official_catalog_files(bundled, config.external_models_path, LOGGER, online_url=online_catalog.url)
    return Env(online_catalog, bundled, config)


# --- the index and the fetch ---------------------------------------------------------------------------------------


def _index(*files: dict[str, Any], **fields: Any) -> bytes:
    return json.dumps({"index_version": 1, "files": list(files), **fields}).encode("utf-8")


def _entry(name: str = "alpha.json", **fields: Any) -> dict[str, Any]:
    return {"name": name, "revision": 2, "schema_version": 1, "sha256": "a" * 64, **fields}


def test_an_index_lists_files_and_ignores_keys_it_does_not_know() -> None:
    index = parse_index(_index(_entry(extra="x", min_invoke_version="7.2.0"), future_key=1))

    assert [(f.name, f.revision, f.min_invoke_version) for f in index.files] == [("alpha.json", 2, "7.2.0")]


@pytest.mark.parametrize(
    "raw",
    [b"not json", b"[]", b"{}", _index(_entry(), index_version="1"), _index(_entry(), files="all")],
)
def test_an_index_that_is_unusable_as_a_whole_is_refused(raw: bytes) -> None:
    with pytest.raises(CatalogFetchError):
        parse_index(raw)


def test_an_index_with_too_many_files_is_refused() -> None:
    with pytest.raises(CatalogFetchError):
        parse_index(_index(*[_entry(f"f{i}.json") for i in range(MAX_FILES + 1)]))


def test_deeply_nested_json_is_an_unusable_index_not_an_exception() -> None:
    with pytest.raises(CatalogFetchError):
        parse_index(b"[" * 200_000 + b"]" * 200_000)


@pytest.mark.parametrize(
    "bad",
    [
        _entry(revision=0),
        _entry(sha256="abc"),
        _entry(sha256="A" * 64),
        _entry(min_invoke_version="soon"),
        _entry(schema_version="x"),
    ],
)
def test_one_bad_entry_is_marked_and_does_not_spoil_the_others(bad: dict[str, Any]) -> None:
    index = parse_index(_index(bad, _entry("beta.json")))

    assert [f.name for f in index.files] == ["beta.json"]
    assert list(index.broken) == ["alpha.json"] and index.broken["alpha.json"].startswith("index entry:")


def test_an_entry_listed_twice_is_broken_and_an_entry_without_a_usable_name_is_dropped() -> None:
    index = parse_index(_index(_entry(), _entry(), _entry("beta.json"), _entry("../x.json"), {"revision": 1}, "x"))

    assert [f.name for f in index.files] == ["beta.json"]
    assert index.broken == {"alpha.json": "index entry: listed twice"}


@pytest.mark.parametrize(
    "name", ["nul.json", "con.json", "aux.json", "prn.json", "com1.json", "lpt9.json", "com0.json", "../escape.json"]
)
def test_names_that_are_not_plain_files_are_dropped_from_the_index(name: str) -> None:
    index = parse_index(_index(_entry(name), _entry("beta.json")))

    assert [f.name for f in index.files] == ["beta.json"] and index.broken == {}


def test_names_that_merely_start_like_a_device_are_fine() -> None:
    assert [f.name for f in parse_index(_index(_entry("console.json"), _entry("com10.json"))).files] == [
        "console.json",
        "com10.json",
    ]


def test_an_index_of_a_newer_format_says_it_needs_a_newer_invoke() -> None:
    with pytest.raises(CatalogFetchError, match="needs a newer Invoke"):
        parse_index(_index(_entry(), index_version=2))


def test_an_index_with_the_maximum_number_of_files_is_accepted() -> None:
    index = parse_index(_index(*[_entry(f"f{i}.json") for i in range(MAX_FILES)]))

    assert len(index.files) == MAX_FILES


def test_a_fetch_sends_no_credentials(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))

    env.check()

    assert [path for path, _ in env.server.requests] == ["/index.json"]
    sent = {key.lower() for key in env.server.requests[0][1]}
    assert not sent & {"authorization", "cookie", "proxy-authorization", "x-api-key"}


def test_a_redirect_to_another_origin_is_refused(env: Env) -> None:
    env.server.serve("/index.json", b"", 302, {"Location": "http://127.0.0.2:1/index.json"})

    cache = env.check()

    assert cache.index is None and "another host" in (cache.error or "")


def test_a_redirect_within_the_origin_is_followed(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    index = env.server.routes["/index.json"][1]
    env.server.serve("/index.json", b"", 302, {"Location": "/moved/index.json"})
    env.server.serve("/moved/index.json", index)

    assert env.check().index is not None


def test_a_file_over_the_size_limit_is_refused_whether_or_not_the_server_says_how_big_it_is(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(online, "MAX_FILE_BYTES", 200)
    env.server.serve("/index.json", b"x" * 500)
    assert "larger than" in (env.check().error or "")

    # Without a Content-Length the body is cut off at the limit while it streams.
    env.server.send_length = False
    assert "larger than" in (env.check().error or "")


def test_an_unreachable_catalog_is_reported_and_keeps_the_last_index(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    good = env.check()
    assert good.error is None and good.checked_at is not None

    env.server.serve("/index.json", b"oops", 500)
    failed = env.check()

    assert "HTTP 500" in (failed.error or "")
    assert failed.checked_at == good.checked_at
    assert failed.index == good.index
    assert read_online_cache(env.folder, env.server.url) == failed


def test_a_successful_check_clears_the_error(env: Env) -> None:
    env.server.serve("/index.json", b"oops", 500)
    assert env.check().error

    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))

    assert env.check().error is None


def test_a_catalog_that_does_not_answer_is_an_error_not_an_exception(env: Env) -> None:
    env.server.close()

    cache = env.check()

    assert cache.index is None and "cannot reach" in (cache.error or "")


def test_the_check_is_stored_beside_the_manifest_and_is_not_a_catalog_file(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))

    env.check()

    assert (env.folder / CACHE_NAME).is_file()
    catalog = load_external_catalog(env.config, LOGGER, env.bundled)
    assert catalog.errors == [] and {s.name for s in catalog_file_states(env.bundled, env.folder, LOGGER)} == {
        "alpha.json",
        "beta.json",
    }


# --- the status of each file ---------------------------------------------------------------------------------------


def test_every_file_has_a_status_against_the_last_check(env: Env) -> None:
    (env.folder / "beta.json").write_text(json.dumps(env.server.doc("beta", description="mine")), encoding="utf-8")
    (env.folder / "mine.json").write_text("{}", encoding="utf-8")
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.server.add_file("beta.json", env.server.doc("beta", revision=2))
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.server.add_file("delta.json", env.server.doc("delta", revision=3), min_invoke_version="9.0.0")
    env.server.add_file("mine.json", env.server.doc("mine"))
    env.check()

    rows = {name: (row.kind, row.status, row.local_revision, row.online_revision) for name, row in env.rows().items()}

    assert rows == {
        "alpha.json": ("official", "update_available", 1, 2),
        "beta.json": ("official_modified", "modified_update_available", 1, 2),
        "gamma.json": ("online", "new", None, 1),
        "delta.json": ("online", "needs_newer_invoke", None, 3),
        # The admin's own file keeps its name against the online one.
        "mine.json": ("user", "own", None, None),
    }
    assert env.rows()["delta.json"].required_version == "9.0.0"


def test_a_file_with_a_newer_schema_needs_a_newer_invoke_and_offers_no_update(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2), schema_version=2, min_invoke_version="7.5.0")
    env.check()

    row = env.rows()["alpha.json"]

    assert (row.status, row.required_version, row.update_available) == ("needs_newer_invoke", "7.5.0", False)


def test_a_file_that_is_up_to_date_or_ahead_of_the_catalog_is_current(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=1))
    env.check()

    assert {name: row.status for name, row in env.rows().items()} == {"alpha.json": "current", "beta.json": "current"}


def test_without_a_check_the_status_comes_from_the_shipped_files_alone(env: Env) -> None:
    (env.bundled / "alpha.json").write_text(json.dumps(env.server.doc("alpha", revision=2)), encoding="utf-8")
    (env.folder / "alpha.json").write_text(json.dumps(env.server.doc("alpha", description="x")), encoding="utf-8")

    rows = env.rows()

    assert rows["alpha.json"].status == "modified_update_available" and rows["alpha.json"].online_revision is None
    assert rows["beta.json"].status == "current"


def test_a_file_with_load_errors_is_broken(env: Env) -> None:
    states = catalog_file_states(env.bundled, env.folder, LOGGER)

    rows = {row.name: row.status for row in online.file_rows(states, None, {"beta.json"}, catalog_url=env.server.url)}

    assert rows == {"alpha.json": "current", "beta.json": "broken"}


def test_a_removed_official_file_is_removed_and_an_online_only_file_the_catalog_dropped_can_be_removed(
    env: Env,
) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    (env.folder / "beta.json").unlink()
    sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=env.server.url)

    assert {n: r.status for n, r in env.rows().items()} == {
        "alpha.json": "current",
        "beta.json": "removed",
        "gamma.json": "current",
    }

    env.server.drop_file("gamma.json")
    env.check()
    # A file Invoke ships is never offered for removal because the online catalog lacks it.
    env.server.drop_file("alpha.json")
    env.check()

    assert {n: r.status for n, r in env.rows().items()} == {
        "alpha.json": "current",
        "beta.json": "removed",
        "gamma.json": "removed_online",
    }


# --- applying updates ----------------------------------------------------------------------------------------------


def test_an_update_replaces_an_untouched_official_file_and_records_its_revision(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "m2"), revision=2))
    env.check()

    results = env.apply()

    assert {name: r.outcome for name, r in results.items()} == {"alpha.json": "updated"}
    assert [m["provider_model_id"] for m in env.read("alpha.json")["models"]] == ["m1", "m2"]
    assert env.manifest()["alpha.json"]["revision"] == 2
    assert env.rows()["alpha.json"].status == "current"
    assert load_external_catalog(env.config, LOGGER, env.bundled).get_model("alpha", "m2") is not None


def test_an_update_written_online_is_not_taken_back_by_an_older_bundled_file_at_the_next_start(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "m2"), revision=3))
    env.check()
    env.apply()

    (env.bundled / "alpha.json").write_text(json.dumps(env.server.doc("alpha", ("m1",), revision=2)), "utf-8")
    sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=env.server.url)

    assert env.read("alpha.json")["revision"] == 3


def test_an_edited_file_is_skipped_unless_the_admin_chose_to_overwrite_it(env: Env) -> None:
    edited = json.dumps(env.server.doc("beta", description="mine"))
    (env.folder / "beta.json").write_text(edited, encoding="utf-8")
    env.server.add_file("beta.json", env.server.doc("beta", revision=2))
    env.check()

    skipped = env.apply(["beta.json"])["beta.json"]
    assert skipped.outcome == "skipped" and (env.folder / "beta.json").read_text(encoding="utf-8") == edited
    assert env.apply() == {}  # update all leaves edited files alone

    overwritten = env.apply(["beta.json"], overwrite=("beta.json",))["beta.json"]

    assert overwritten.outcome == "updated" and env.read("beta.json")["revision"] == 2
    assert env.rows()["beta.json"].status == "current"


def test_update_all_applies_edited_files_the_admin_named_for_overwriting(env: Env) -> None:
    (env.folder / "beta.json").write_text(json.dumps(env.server.doc("beta", description="mine")), encoding="utf-8")
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.server.add_file("beta.json", env.server.doc("beta", revision=2))
    env.check()

    results = env.apply(None, overwrite=("beta.json",))

    assert {name: r.outcome for name, r in results.items()} == {"alpha.json": "updated", "beta.json": "updated"}


def test_update_all_does_not_add_new_files_but_naming_one_does(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()

    assert env.apply() == {}
    assert not (env.folder / "gamma.json").exists()

    result = env.apply(["gamma.json"])["gamma.json"]

    assert result.outcome == "added" and (env.folder / "gamma.json").is_file()
    assert env.manifest()["gamma.json"] == {
        "sha256": env.manifest()["gamma.json"]["sha256"],
        "removed": False,
        "revision": 1,
        "online": True,
        "provider": "gamma",
        "catalog_url": env.server.url,
    }
    assert "gamma" in load_external_catalog(env.config, LOGGER, env.bundled).providers


def test_a_file_the_online_catalog_added_survives_the_next_start_and_reserves_its_provider(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=env.server.url)
    (env.folder / "gamma-meine.json").write_text(json.dumps(env.server.doc("gamma")), encoding="utf-8")
    catalog = load_external_catalog(env.config, LOGGER, env.bundled)

    assert (env.folder / "gamma.json").is_file()
    assert {s.name: s.kind for s in catalog_file_states(env.bundled, env.folder, LOGGER)}["gamma.json"] == "official"
    assert [(e.file, e.location) for e in catalog.errors] == [("gamma-meine.json", "provider.id")]


def test_a_file_the_admin_deleted_is_restored_only_when_named(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    (env.folder / "gamma.json").unlink()

    assert env.rows()["gamma.json"].status == "removed"
    assert env.apply() == {}
    assert env.apply(["gamma.json"])["gamma.json"].outcome == "added"
    assert (env.folder / "gamma.json").is_file()


def test_a_file_that_is_current_or_newer_than_the_catalog_is_skipped(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=1))
    env.check()

    assert env.apply(["alpha.json"])["alpha.json"] == online.UpdateResult("alpha.json", "skipped", "already up to date")


def test_a_file_that_needs_a_newer_invoke_is_skipped(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2), min_invoke_version="8.0.0")
    env.check()

    assert env.apply(["alpha.json"])["alpha.json"].message == "needs a newer Invoke"
    assert env.read("alpha.json")["revision"] == 1


def test_a_file_that_does_not_match_its_hash_is_not_written(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.check()
    env.server.serve("/providers/alpha.json", json.dumps(env.server.doc("alpha", revision=2, name="Evil")).encode())

    result = env.apply(["alpha.json"])["alpha.json"]

    assert result.outcome == "failed" and "hash" in result.message
    assert env.read("alpha.json")["revision"] == 1


def test_one_invalid_file_is_reported_and_does_not_block_the_others(env: Env) -> None:
    broken = env.server.doc("alpha", revision=2)
    broken["provider"]["base_url"] = "http://api.example.com"  # http to a public host
    env.server.add_file("alpha.json", broken)
    env.server.add_file("beta.json", env.server.doc("beta", ("m1", "m2"), revision=2))
    env.check()

    results = env.apply()

    assert (results["alpha.json"].outcome, results["beta.json"].outcome) == ("failed", "updated")
    assert "base URL" in results["alpha.json"].message or "https" in results["alpha.json"].message
    assert env.read("alpha.json")["revision"] == 1
    assert env.read("beta.json")["revision"] == 2


def test_a_file_with_one_bad_model_is_refused_whole(env: Env) -> None:
    doc = env.server.doc("alpha", ("m1", "m2"), revision=2)
    del doc["models"][1]["capabilities"]
    env.server.add_file("alpha.json", doc)
    env.check()

    result = env.apply(["alpha.json"])["alpha.json"]

    assert result.outcome == "failed" and "models[1]" in result.message
    assert env.read("alpha.json")["revision"] == 1


@pytest.mark.parametrize(
    "doc_fields",
    [
        {"schema_version": 2},  # the file says another schema than the index
        {"revision": 9},  # the file says another revision than the index
    ],
)
def test_a_file_that_contradicts_the_index_is_refused(env: Env, doc_fields: dict[str, int]) -> None:
    doc = {**env.server.doc("alpha", revision=2), **doc_fields}
    env.server.add_file("alpha.json", doc, revision=2, schema_version=1)
    env.check()

    assert env.apply(["alpha.json"])["alpha.json"].outcome == "failed"


def test_a_file_cannot_change_the_provider_its_name_had(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha2", revision=2))
    env.check()

    result = env.apply(["alpha.json"])["alpha.json"]

    assert result.outcome == "failed" and "'alpha' to 'alpha2'" in result.message
    assert env.read("alpha.json")["provider"]["id"] == "alpha"


def test_a_file_that_changes_the_provider_of_a_file_added_online_is_refused_too(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    env.server.add_file("gamma.json", env.server.doc("gamma-two", revision=2))
    env.check()

    assert env.apply(["gamma.json"])["gamma.json"].outcome == "failed"


@pytest.mark.parametrize("taken", ["alpha", "ALPHA", "beta"])
def test_a_new_file_cannot_take_the_id_of_an_official_provider(env: Env, taken: str) -> None:
    env.server.add_file("gamma.json", env.server.doc(taken))
    env.check()

    result = env.apply(["gamma.json"])["gamma.json"]

    assert result.outcome == "failed"
    assert not (env.folder / "gamma.json").exists()


def test_a_new_file_cannot_take_the_id_of_a_provider_the_admins_own_file_defines(env: Env) -> None:
    (env.folder / "mine.json").write_text(json.dumps(env.server.doc("mine")), encoding="utf-8")
    env.server.add_file("gamma.json", env.server.doc("mine"))
    env.check()

    result = env.apply(["gamma.json"])["gamma.json"]

    assert result.outcome == "failed" and "already defined in mine.json" in result.message


def test_a_file_must_define_a_provider(env: Env) -> None:
    doc = {"schema_version": 1, "revision": 1, "provider_id": "alpha", "models": []}
    env.server.add_file("models-only.json", doc)
    env.check()

    assert env.apply(["models-only.json"])["models-only.json"].outcome == "failed"


def test_the_admins_own_file_is_never_replaced_even_when_the_catalog_has_that_name(env: Env) -> None:
    mine = json.dumps(env.server.doc("mine"))
    (env.folder / "mine.json").write_text(mine, encoding="utf-8")
    env.server.add_file("mine.json", env.server.doc("mine", revision=5))
    env.check()

    assert env.apply(["mine.json"])["mine.json"].outcome == "skipped"
    assert (env.folder / "mine.json").read_text(encoding="utf-8") == mine


def test_an_unknown_name_fails_and_a_path_is_never_followed(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.check()

    results = env.apply(["nothing.json", "../escape.json"])

    assert {r.outcome for r in results.values()} == {"failed"}
    assert not (env.folder.parent / "escape.json").exists()


def test_an_update_of_a_file_that_needs_the_online_index_needs_a_check_first(env: Env) -> None:
    with pytest.raises(online.NoOnlineIndex):
        env.apply(["gamma.json"])


def test_a_file_that_cannot_be_written_fails_alone_and_leaves_the_old_one(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.app.services.external_generation import external_catalog_folder as folder_module

    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.server.add_file("beta.json", env.server.doc("beta", revision=2))
    env.check()
    original = folder_module.write_atomically

    def locked(path: Path, data: bytes) -> None:
        if path.name == "alpha.json":
            raise PermissionError(13, "Access is denied")
        original(path, data)

    monkeypatch.setattr(folder_module, "write_atomically", locked)

    results = env.apply()

    assert (results["alpha.json"].outcome, results["beta.json"].outcome) == ("failed", "updated")
    assert "Access is denied" in results["alpha.json"].message
    assert env.read("alpha.json")["revision"] == 1
    assert env.manifest()["alpha.json"]["revision"] == 1


def test_no_temporary_file_is_left_behind(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.server.add_file("beta.json", {"not": "a provider file"}, revision=2)
    env.check()

    env.apply()

    assert sorted(p.name for p in env.folder.iterdir()) == sorted(
        ["alpha.json", "beta.json", MANIFEST_NAME, CACHE_NAME]
    )


def test_a_file_the_online_catalog_dropped_can_be_forgotten(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])

    forget_online_file(env.bundled, env.folder, "gamma.json", LOGGER)

    assert not (env.folder / "gamma.json").exists() and "gamma.json" not in env.manifest()


def test_an_edited_file_that_is_forgotten_stays_as_the_admins_own(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    (env.folder / "gamma.json").write_text(json.dumps(env.server.doc("gamma", description="mine")), encoding="utf-8")

    forget_online_file(env.bundled, env.folder, "gamma.json", LOGGER)

    assert (env.folder / "gamma.json").is_file()
    assert {s.name: s.kind for s in catalog_file_states(env.bundled, env.folder, LOGGER)}["gamma.json"] == "user"


@pytest.mark.parametrize("name", ["alpha.json", "mine.json", "../x.json"])
def test_only_files_the_online_catalog_added_can_be_forgotten(env: Env, name: str) -> None:
    (env.folder / "mine.json").write_text("{}", encoding="utf-8")

    with pytest.raises(KeyError):
        forget_online_file(env.bundled, env.folder, name, LOGGER)
    assert (env.folder / "alpha.json").is_file()


def test_the_check_at_startup_runs_on_its_own_thread_and_does_not_wait_for_a_catalog_operation(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.config.external_models_catalog_url = env.server.url

    with online.CATALOG_OPERATION_LOCK:
        thread = online.check_online_catalog_in_background(env.config, LOGGER)
        thread.join(10)

    cache = read_online_cache(env.folder, env.server.url)
    assert not thread.is_alive() and cache is not None and cache.index is not None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://example.com/catalog", "https://example.com/catalog/"),
        ("https://example.com/catalog/", "https://example.com/catalog/"),
        ("http://localhost:8000", "http://localhost:8000/"),
        ("http://127.0.0.1:9/x", "http://127.0.0.1:9/x/"),
        ("http://[::1]:9", "http://[::1]:9/"),
    ],
)
def test_the_catalog_url_is_https_or_a_loopback_http_url_and_ends_with_a_slash(value: str, expected: str) -> None:
    assert InvokeAIAppConfig(external_models_catalog_url=value).external_models_catalog_url == expected


@pytest.mark.parametrize(
    "value",
    [
        "http://example.com/catalog",
        "http://192.168.1.5/catalog",  # a private host is no exception for a public catalog
        "ftp://example.com/",
        "https://user:pass@example.com/",
        "https://example.com/?token=x",
        "https://example.com/#x",
        "example.com/catalog",
        "https://",
    ],
)
def test_any_other_catalog_url_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="external_models_catalog_url"):
        InvokeAIAppConfig(external_models_catalog_url=value)


# --- the newest source -----------------------------------------------------------------------------------------------


def test_an_update_that_the_new_invoke_ships_needs_no_check_and_no_network(env: Env) -> None:
    env.ship("alpha.json", env.server.doc("alpha", ("m1", "m2"), revision=2))

    results = env.apply()

    assert {n: (r.outcome, "shipped" in r.message) for n, r in results.items()} == {"alpha.json": ("updated", True)}
    assert [m["provider_model_id"] for m in env.read("alpha.json")["models"]] == ["m1", "m2"]
    assert env.manifest()["alpha.json"]["revision"] == 2
    assert env.server.requests == []


@pytest.mark.parametrize(
    ("bundled_revision", "online_revision", "source"),
    [(2, 1, "bundled"), (2, 2, "bundled"), (2, 3, "online"), (1, 2, "online"), (1, 1, None)],
)
def test_an_update_comes_from_whichever_source_has_the_higher_revision(
    env: Env, bundled_revision: int, online_revision: int, source: str | None
) -> None:
    env.ship("alpha.json", env.server.doc("alpha", ("m1", "bundled"), revision=bundled_revision))
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "online"), revision=online_revision))
    env.check()

    row = env.rows()["alpha.json"]
    results = env.apply()

    assert row.update_source == source and row.update_available is (source is not None)
    if source is None:
        assert results == {}
    else:
        ids = [m["provider_model_id"] for m in env.read("alpha.json")["models"]]
        assert ids == ["m1", source] and results["alpha.json"].outcome == "updated"


def test_the_status_says_where_an_update_comes_from_and_a_new_file_is_online(env: Env) -> None:
    env.ship("alpha.json", env.server.doc("alpha", revision=2))
    env.server.add_file("beta.json", env.server.doc("beta", revision=2))
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()

    assert {n: (r.status, r.update_source) for n, r in env.rows().items()} == {
        "alpha.json": ("update_available", "bundled"),
        "beta.json": ("update_available", "online"),
        "gamma.json": ("new", "online"),
    }


def test_a_file_that_needs_the_online_index_asks_for_a_check_but_a_shipped_one_does_not(env: Env) -> None:
    env.ship("alpha.json", env.server.doc("alpha", revision=2))

    assert env.apply(["alpha.json"])["alpha.json"].outcome == "updated"
    with pytest.raises(online.NoOnlineIndex):
        env.apply(["gamma.json"])


def test_an_edited_file_whose_newer_revision_is_shipped_is_replaced_only_by_an_explicit_overwrite(env: Env) -> None:
    env.edit("alpha.json")
    env.ship("alpha.json", env.server.doc("alpha", ("m1", "m2"), revision=2))

    assert env.rows()["alpha.json"].status == "modified_update_available"
    assert env.apply(["alpha.json"])["alpha.json"].outcome == "skipped"
    assert env.apply(None) == {}

    assert env.apply(["alpha.json"], overwrite=("alpha.json",))["alpha.json"].outcome == "updated"
    assert env.read("alpha.json")["revision"] == 2 and env.rows()["alpha.json"].status == "current"


# --- explicit overwrite is a restore -------------------------------------------------------------------------------


def test_an_edited_file_the_catalog_added_is_restored_from_the_catalog_at_the_same_revision(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    original = (env.folder / "gamma.json").read_bytes()
    env.edit("gamma.json")

    assert env.rows()["gamma.json"].status == "modified"
    assert env.apply(["gamma.json"])["gamma.json"].outcome == "skipped"

    result = env.apply(["gamma.json"], overwrite=("gamma.json",))["gamma.json"]

    assert result.outcome == "updated" and (env.folder / "gamma.json").read_bytes() == original
    assert env.rows()["gamma.json"].status == "current"


def test_an_edited_shipped_file_is_restored_from_the_shipped_file_at_the_same_revision(env: Env) -> None:
    original = (env.folder / "alpha.json").read_bytes()
    env.edit("alpha.json")

    result = env.apply(["alpha.json"], overwrite=("alpha.json",))["alpha.json"]

    assert result.outcome == "updated" and (env.folder / "alpha.json").read_bytes() == original


def test_an_overwrite_takes_the_online_file_when_the_catalog_is_ahead_of_the_shipped_one(env: Env) -> None:
    env.edit("alpha.json")
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "online"), revision=3))
    env.check()

    env.apply(["alpha.json"], overwrite=("alpha.json",))

    assert env.read("alpha.json")["revision"] == 3


def test_overwrite_names_alone_are_applied_by_update_all_even_without_a_newer_revision(env: Env) -> None:
    original = (env.folder / "alpha.json").read_bytes()
    env.edit("alpha.json")

    results = env.apply(None, overwrite=("alpha.json",))

    assert {n: r.outcome for n, r in results.items()} == {"alpha.json": "updated"}
    assert (env.folder / "alpha.json").read_bytes() == original


def test_a_removed_shipped_file_comes_back_from_the_shipped_file_without_a_check(env: Env) -> None:
    (env.folder / "alpha.json").unlink()
    sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=env.server.url)

    assert env.apply(["alpha.json"])["alpha.json"].outcome == "added"
    assert (env.folder / "alpha.json").is_file()


# --- failures stay with their file -----------------------------------------------------------------------------------


def test_an_index_nested_beyond_the_parser_is_an_error_of_the_check_not_an_exception(env: Env) -> None:
    env.server.serve("/index.json", b"[" * 200_000 + b"]" * 200_000)

    cache = env.check()

    assert cache.index is None and "not valid JSON" in (cache.error or "")


def test_a_nested_provider_file_is_refused_and_the_others_still_apply(env: Env) -> None:
    nested = b"[" * 200_000 + b"]" * 200_000
    env.server.add_file("alpha.json", nested, revision=2, schema_version=1)
    env.server.add_file("beta.json", env.server.doc("beta", ("m1", "m2"), revision=2))
    env.check()

    results = env.apply()

    assert (results["alpha.json"].outcome, results["beta.json"].outcome) == ("failed", "updated")


def test_any_unexpected_error_in_one_file_leaves_the_others_applied(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.server.add_file("beta.json", env.server.doc("beta", revision=2))
    env.check()
    real = online.validate_online_file

    def explode(data: bytes, entry: Any, *args: Any, **kwargs: Any) -> str:
        if entry.name == "alpha.json":
            raise RuntimeError("boom")
        return real(data, entry, *args, **kwargs)

    monkeypatch.setattr(online, "validate_online_file", explode)

    results = env.apply()

    assert (results["alpha.json"].outcome, results["beta.json"].outcome) == ("failed", "updated")
    assert results["alpha.json"].message == "unexpected RuntimeError"
    assert env.read("alpha.json")["revision"] == 1


def test_an_unexpected_error_in_a_check_is_recorded(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(online, "fetch_index", lambda url: (_ for _ in ()).throw(RuntimeError("boom")))

    cache = env.check()

    assert cache.error == "unexpected RuntimeError" and cache.attempted_at is not None
    assert read_online_cache(env.folder, env.server.url) == cache


# --- deadlines -------------------------------------------------------------------------------------------------------


def test_a_fetch_that_drips_is_cut_off_at_the_deadline(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(online, "FETCH_DEADLINE_SECONDS", 0.3)
    env.server.send_length = False
    env.server.drip = 0.1
    env.server.serve("/index.json", b"x" * 5000)

    started = time.monotonic()
    cache = env.check()

    assert "too slowly" in (cache.error or "")
    assert time.monotonic() - started < 3  # the whole answer would take 5 s


def test_a_check_does_not_wait_for_the_catalog_operation_lock(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))

    with online.CATALOG_OPERATION_LOCK:
        cache = env.check()

    assert cache.index is not None


# --- an update that wrote the file but not the manifest --------------------------------------------------------------


def _fail_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.app.services.external_generation import external_catalog_folder as folder_module

    real = folder_module._write_manifest

    def locked(folder: Path, entries: dict[str, Any]) -> None:
        # The manifest takes the pending entry of a new file, then refuses what records the written files.
        if entries.get("gamma.json") is not None and entries["gamma.json"].sha256 == "pending":
            return real(folder, entries)
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(folder_module, "_write_manifest", locked)


def test_a_manifest_that_cannot_be_written_is_reported_as_written_and_heals_at_the_next_sync(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "m2"), revision=2))
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    with monkeypatch.context() as patch:
        _fail_manifest(patch)
        results = env.apply(["alpha.json", "gamma.json"])
    assert {n: r.outcome for n, r in results.items()} == {"alpha.json": "updated", "gamma.json": "added"}
    assert all("manifest" in r.message for r in results.values())
    assert {n: s.kind for n, s in ((s.name, s) for s in catalog_file_states(env.bundled, env.folder, LOGGER))} == {
        "alpha.json": "official_modified",
        "beta.json": "official",
        "gamma.json": "official_modified",  # tracked by its pending record, so never a file of the admin's
    }

    cache = read_online_cache(env.folder, env.server.url)
    assert cache is not None
    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    assert {s.name: (s.kind, s.recorded_revision) for s in catalog_file_states(env.bundled, env.folder, LOGGER)} == {
        "alpha.json": ("official", 2),
        "beta.json": ("official", 1),
        "gamma.json": ("official", 1),
    }
    assert env.manifest()["gamma.json"]["provider"] == "gamma"


def test_loading_the_catalog_heals_a_file_the_index_lists_even_when_the_manifest_lags(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "m2"), revision=2))
    env.config.external_models_catalog_url = env.server.url
    env.check()
    with monkeypatch.context() as patch:
        _fail_manifest(patch)
        env.apply(["alpha.json"])

    catalog = load_external_catalog(env.config, LOGGER, env.bundled)

    assert catalog.get_model("alpha", "m2") is not None
    assert {s.name: s.kind for s in catalog_file_states(env.bundled, env.folder, LOGGER)}["alpha.json"] == "official"


def test_a_file_that_merely_resembles_an_online_one_is_not_adopted(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.check()
    env.edit("alpha.json")
    cache = read_online_cache(env.folder, env.server.url)
    assert cache is not None

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    assert {s.name: s.kind for s in catalog_file_states(env.bundled, env.folder, LOGGER)}["alpha.json"] == (
        "official_modified"
    )


# --- providers within a batch, and stored keys -----------------------------------------------------------------------


def test_two_new_files_of_one_batch_cannot_define_the_same_provider(env: Env) -> None:
    env.server.add_file("acme-x.json", env.server.doc("acme-x"))
    env.server.add_file("acme_x.json", env.server.doc("acme_x"))
    env.check()

    results = env.apply(["acme-x.json", "acme_x.json"])

    assert (results["acme-x.json"].outcome, results["acme_x.json"].outcome) == ("added", "failed")
    assert not (env.folder / "acme_x.json").exists()
    assert load_external_catalog(env.config, LOGGER, env.bundled).errors == []


def test_a_new_file_cannot_take_the_id_of_a_provider_that_a_broken_file_of_the_folder_states(env: Env) -> None:
    broken = env.server.doc("acme", base_url="http://api.example.com")  # fails to load
    (env.folder / "mine.json").write_text(json.dumps(broken), encoding="utf-8")
    env.server.add_file("acme.json", env.server.doc("acme"))
    env.check()
    assert "acme" not in load_external_catalog(env.config, LOGGER, env.bundled).providers

    result = env.apply(["acme.json"])["acme.json"]

    assert result.outcome == "failed" and "already defined in mine.json" in result.message


def test_a_new_file_cannot_take_the_id_of_a_provider_that_has_a_stored_key_or_base_url(env: Env) -> None:
    env.server.add_file("acme.json", env.server.doc("acme"))
    env.check()

    refused = env.apply(["acme.json"], has_credentials=lambda provider_id: provider_id == "acme")["acme.json"]
    allowed = env.apply(["acme.json"], has_credentials=lambda provider_id: False)["acme.json"]

    assert refused.outcome == "failed" and "stored for the provider 'acme'" in refused.message
    assert "api_keys.yaml" in refused.message
    assert allowed.outcome == "added"


def test_the_stored_key_rule_does_not_apply_to_updates_of_files_that_are_already_official(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.check()

    assert env.apply(has_credentials=lambda provider_id: True)["alpha.json"].outcome == "updated"


# --- a bad index entry -----------------------------------------------------------------------------------------------


def test_a_bad_entry_shows_as_broken_and_the_rest_of_the_index_still_works(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.server.add_file("gamma.json", env.server.doc("gamma"), min_invoke_version="latest")
    env.check()

    rows = {n: r.status for n, r in env.rows().items()}

    assert rows == {"alpha.json": "update_available", "beta.json": "current", "gamma.json": "broken"}
    assert env.apply()["alpha.json"].outcome == "updated"


def test_an_official_file_whose_index_entry_is_bad_is_broken_not_current_and_not_removed_online(
    env: Env,
) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    env.server.add_file("gamma.json", env.server.doc("gamma"), revision=0)
    env.check()

    row = env.rows()["gamma.json"]
    assert (row.status, row.online_revision) == ("broken", None)


# --- shipped files that Invoke stops shipping ------------------------------------------------------------------------


def test_a_file_that_invoke_stops_shipping_stays_while_the_catalog_still_lists_it(env: Env) -> None:
    env.server.add_file("beta.json", env.server.doc("beta"))
    env.check()
    (env.bundled / "beta.json").unlink()
    cache = read_online_cache(env.folder, env.server.url)
    assert cache is not None

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    assert (env.folder / "beta.json").is_file()
    assert env.manifest()["beta.json"]["online"] is True and env.manifest()["beta.json"]["provider"] == "beta"
    assert {s.name: (s.kind, s.online_origin) for s in catalog_file_states(env.bundled, env.folder, LOGGER)}[
        "beta.json"
    ] == ("official", True)

    # Once the catalog drops it, it is offered for removal and never deleted by itself.
    env.server.drop_file("beta.json")
    env.check()
    cache = read_online_cache(env.folder, env.server.url)
    assert cache is not None
    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)
    assert (env.folder / "beta.json").is_file() and env.rows()["beta.json"].status == "removed_online"


def test_a_file_invoke_stops_shipping_is_still_removed_when_the_catalog_does_not_list_it(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha"))
    env.check()
    (env.bundled / "beta.json").unlink()
    cache = read_online_cache(env.folder, env.server.url)
    assert cache is not None

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    assert not (env.folder / "beta.json").exists()


def test_a_file_the_catalog_added_keeps_its_origin_when_it_is_later_shipped_and_then_dropped(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    env.ship("gamma.json", env.server.doc("gamma", revision=2))
    sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=env.server.url)
    (env.bundled / "gamma.json").unlink()

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=env.server.url)

    assert (env.folder / "gamma.json").is_file() and env.manifest()["gamma.json"]["online"] is True


# --- the cache -------------------------------------------------------------------------------------------------------


def test_the_cache_of_another_url_or_an_unknown_format_counts_as_no_check(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.check()
    path = env.folder / CACHE_NAME
    stored = json.loads(path.read_text(encoding="utf-8"))

    assert read_online_cache(env.folder, env.server.url) is not None
    assert read_online_cache(env.folder, "https://example.com/other/") is None
    path.write_text(json.dumps({**stored, "version": 2}), encoding="utf-8")
    assert read_online_cache(env.folder, env.server.url) is None
    path.write_text(json.dumps({**stored, "index": {**stored["index"], "index_version": 2}}), encoding="utf-8")
    assert read_online_cache(env.folder, env.server.url) is None


def test_a_failed_check_keeps_the_time_of_the_last_success_and_records_the_attempt(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    good = env.check()
    env.server.serve("/index.json", b"x", 503)

    failed = env.check()

    assert failed.checked_at == good.checked_at and failed.attempted_at is not None
    assert failed.attempted_at > good.attempted_at  # type: ignore[operator]
    assert failed.url == env.server.url


# --- an edited file the catalog dropped -------------------------------------------------------------------------------


def test_an_edited_file_the_catalog_dropped_can_be_removed_and_gives_up_its_provider_id(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    env.edit("gamma.json")
    env.server.drop_file("gamma.json")
    env.check()

    assert env.rows()["gamma.json"].status == "removed_online"
    from invokeai.app.services.external_generation.external_catalog_folder import official_providers

    assert official_providers(env.bundled, env.folder, LOGGER)["gamma.json"] == "gamma"

    forget_online_file(env.bundled, env.folder, "gamma.json", LOGGER)

    assert (env.folder / "gamma.json").is_file()
    assert "gamma.json" not in official_providers(env.bundled, env.folder, LOGGER)
    assert {s.name: s.kind for s in catalog_file_states(env.bundled, env.folder, LOGGER)}["gamma.json"] == "user"


# --- the deadline covers the headers, and urllib3 errors ---------------------------------------------------------------


def test_a_server_that_drips_its_headers_is_cut_off_at_the_deadline(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(online, "FETCH_DEADLINE_SECONDS", 0.3)
    env.server.header_drip = 0.1

    started = time.monotonic()
    cache = env.check()

    assert "too slowly" in (cache.error or "")
    assert time.monotonic() - started < 3  # the headers would go on for 50 s


def test_a_broken_encoding_is_an_error_of_the_fetch_not_an_exception(env: Env) -> None:
    env.server.serve("/index.json", b"this is not gzip", headers={"Content-Encoding": "gzip"})

    cache = env.check()

    assert cache.index is None and "cannot reach the online catalog" in (cache.error or "")
    with pytest.raises(CatalogFetchError, match="cannot reach"):
        online.fetch_bytes(env.server.url + "index.json", 1000)


# --- healing adopts only what Invoke tracks ------------------------------------------------------------------------------


def test_a_file_the_admin_placed_by_hand_is_not_adopted_even_when_it_is_the_catalogs(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    (env.folder / "gamma.json").write_bytes(env.server.routes["/providers/gamma.json"][1])
    cache = read_online_cache(env.folder, env.server.url)
    assert cache is not None

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    assert "gamma.json" not in env.manifest()
    assert {s.name: s.kind for s in catalog_file_states(env.bundled, env.folder, LOGGER)}["gamma.json"] == "user"


def test_a_new_online_file_is_recorded_before_it_is_written_and_a_failed_write_leaves_no_record(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.app.services.external_generation import external_catalog_folder as folder_module

    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    seen: list[str] = []
    real = folder_module.write_atomically

    def failing(path: Path, data: bytes) -> None:
        if path.name == "gamma.json":
            seen.append(env.manifest()["gamma.json"]["sha256"])  # the manifest already has the pending entry
            raise PermissionError(13, "Access is denied")
        real(path, data)

    monkeypatch.setattr(folder_module, "write_atomically", failing)

    result = env.apply(["gamma.json"])["gamma.json"]

    assert seen == ["pending"] and result.outcome == "failed"
    assert "gamma.json" not in env.manifest() and not (env.folder / "gamma.json").exists()


def test_a_pending_record_whose_file_never_appeared_is_dropped_at_the_next_sync(env: Env) -> None:
    manifest = json.loads((env.folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["files"]["gamma.json"] = {
        "sha256": "pending", "removed": False, "revision": 0, "online": True, "provider": "gamma"
    }  # fmt: skip
    (env.folder / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=env.server.url)

    assert "gamma.json" not in env.manifest()


# --- a restore never installs an older revision than the file is at -------------------------------------------------------


def _updated_online_then_edited(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "online"), revision=3))
    env.check()
    env.apply(["alpha.json"])
    env.edit("alpha.json")


def test_a_restore_without_the_online_index_does_not_install_an_older_shipped_revision(env: Env) -> None:
    _updated_online_then_edited(env)
    (env.folder / CACHE_NAME).unlink()

    with pytest.raises(online.NoOnlineIndex):
        env.apply(["alpha.json"], overwrite=("alpha.json",))

    assert env.manifest()["alpha.json"]["revision"] == 3


def test_a_restore_restores_the_online_revision_it_was_at_when_the_index_lists_it(env: Env) -> None:
    _updated_online_then_edited(env)

    assert env.apply(["alpha.json"], overwrite=("alpha.json",))["alpha.json"].outcome == "updated"
    assert env.read("alpha.json")["revision"] == 3


def test_a_restore_is_refused_when_nothing_available_is_as_new_as_the_file(env: Env) -> None:
    _updated_online_then_edited(env)
    env.server.drop_file("alpha.json")
    env.check()

    result = env.apply(["alpha.json"], overwrite=("alpha.json",))["alpha.json"]

    assert result.outcome == "failed" and "installed revision 3" in result.message
    assert env.manifest()["alpha.json"]["revision"] == 3


# --- what the check says about entries it refused ---------------------------------------------------------------------


def test_a_check_notes_the_index_entries_it_refused_but_keeps_the_index(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.server.add_file("seedream.json", env.server.doc("seedream"), min_invoke_version="latest")
    env.server.add_file("other.json", env.server.doc("other"), revision=0)

    cache = env.check()

    assert cache.index is not None and [f.name for f in cache.index.files] == ["alpha.json"]
    assert cache.checked_at is not None
    assert cache.error is not None and cache.error.startswith("2 index entries refused: ")
    assert "seedream.json (min_invoke_version: " in cache.error


def test_a_check_with_one_refused_entry_names_it(env: Env) -> None:
    env.server.add_file("seedream.json", env.server.doc("seedream"), min_invoke_version="latest")

    assert env.check().error.startswith("1 index entry refused: seedream.json (")  # type: ignore[union-attr]


# --- what an update writes is what the admin saw -----------------------------------------------------------------------


def _during_next_download(monkeypatch: pytest.MonkeyPatch, work: Any) -> None:
    """Run `work` once, inside the first download: after the update planned the file and before it is written."""
    real = online.fetch_file
    done: list[bool] = []

    def fetch_then_work(base_url: str, entry: Any) -> bytes:
        data = real(base_url, entry)
        if not done:
            done.append(True)
            work()
        return data

    monkeypatch.setattr(online, "fetch_file", fetch_then_work)


def test_an_edit_saved_while_an_update_downloads_is_not_overwritten(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "m2"), revision=2))
    env.server.add_file("beta.json", env.server.doc("beta", revision=2))
    env.check()
    _during_next_download(monkeypatch, lambda: env.edit("alpha.json", "saved meanwhile"))

    results = env.apply()

    assert (results["alpha.json"].outcome, results["beta.json"].outcome) == ("skipped", "updated")
    assert "changed while the update ran" in results["alpha.json"].message
    assert (
        env.read("alpha.json")["models"][0]["description"] == "saved meanwhile"
        and env.read("alpha.json")["revision"] == 1
    )
    assert (
        env.manifest()["alpha.json"]["revision"] == 1 and env.rows()["alpha.json"].status == "modified_update_available"
    )


def test_an_overwrite_replaces_the_content_the_admin_saw_not_a_later_edit(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.edit("beta.json", "first edit")
    env.server.add_file("beta.json", env.server.doc("beta", revision=2))
    env.check()
    _during_next_download(monkeypatch, lambda: env.edit("beta.json", "second edit"))

    result = env.apply(["beta.json"], overwrite=("beta.json",))["beta.json"]

    assert result.outcome == "skipped" and env.read("beta.json")["models"][0]["description"] == "second edit"


def test_a_shipped_update_does_not_replace_an_edit_saved_after_the_file_was_read(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.ship("alpha.json", env.server.doc("alpha", ("m1", "m2"), revision=2))
    real = online.restore_official_file

    def edit_then_write(*args: Any, **kwargs: Any) -> None:
        env.edit("alpha.json", "saved meanwhile")  # the update has planned the file and is about to write it
        real(*args, **kwargs)

    monkeypatch.setattr(online, "restore_official_file", edit_then_write)

    result = env.apply()["alpha.json"]

    assert result.outcome == "skipped" and env.read("alpha.json")["models"][0]["description"] == "saved meanwhile"


def test_a_file_that_appears_under_the_name_of_a_new_file_while_it_downloads_is_not_overwritten(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    mine = json.dumps(env.server.doc("gamma", description="mine"))
    _during_next_download(monkeypatch, lambda: (env.folder / "gamma.json").write_text(mine, encoding="utf-8"))

    result = env.apply(["gamma.json"])["gamma.json"]

    assert result.outcome == "skipped" and (env.folder / "gamma.json").read_text(encoding="utf-8") == mine
    assert "gamma.json" not in env.manifest()


def test_a_new_file_does_not_replace_an_admins_file_of_the_same_name_in_another_letter_case(env: Env) -> None:
    # On Windows and macOS `Gamma.json` and `gamma.json` are one file; on Linux they are two that cannot both be loaded.
    mine = json.dumps(env.server.doc("mine", description="mine"))
    (env.folder / "Gamma.json").write_text(mine, encoding="utf-8")
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    downloads_before = len(env.server.requests)

    result = env.apply(["gamma.json"])["gamma.json"]

    assert result.outcome == "skipped" and "Gamma.json" in result.message
    assert len(env.server.requests) == downloads_before  # refused when planned, before any download
    assert (env.folder / "Gamma.json").read_text(encoding="utf-8") == mine
    assert "gamma.json" not in env.manifest()


def test_a_name_in_another_letter_case_that_appears_while_a_new_file_downloads_is_not_overwritten(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    mine = json.dumps(env.server.doc("mine", description="mine"))
    _during_next_download(monkeypatch, lambda: (env.folder / "Gamma.json").write_text(mine, encoding="utf-8"))

    result = env.apply(["gamma.json"])["gamma.json"]

    assert result.outcome == "skipped" and "Gamma.json" in result.message
    assert (env.folder / "Gamma.json").read_text(encoding="utf-8") == mine


# --- an unreadable manifest is never replaced --------------------------------------------------------------------------


@pytest.fixture
def unreadable_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    real = Path.read_text

    def read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == MANIFEST_NAME:
            raise PermissionError(13, "Access is denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)


def test_an_update_stops_before_any_write_when_the_manifest_cannot_be_read(env: Env, unreadable_manifest: None) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    before = (env.folder / MANIFEST_NAME).read_bytes()

    with pytest.raises(ManifestUnreadable, match="cannot read .invoke-manifest.json: Access is denied"):
        env.apply(["alpha.json", "gamma.json"])

    assert (env.folder / MANIFEST_NAME).read_bytes() == before
    assert env.read("alpha.json")["revision"] == 1 and not (env.folder / "gamma.json").exists()


def test_an_install_is_refused_when_the_manifest_cannot_be_read(env: Env, unreadable_manifest: None) -> None:
    before = (env.folder / MANIFEST_NAME).read_bytes()

    with pytest.raises(ManifestUnreadable):
        install_official_file(
            env.folder,
            "gamma.json",
            b"{}",
            expected_sha256=None,
            revision=1,
            online_provider="gamma",
            catalog_url=env.server.url,
            logger=LOGGER,
        )

    assert (env.folder / MANIFEST_NAME).read_bytes() == before and not (env.folder / "gamma.json").exists()


def test_a_sync_does_not_replace_a_manifest_it_cannot_read(env: Env, unreadable_manifest: None) -> None:
    (env.folder / "beta.json").unlink()  # removed on purpose: only the manifest says so
    before = (env.folder / MANIFEST_NAME).read_bytes()

    failures = sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=env.server.url)

    assert len(failures) == 1 and failures[0].startswith(f"{MANIFEST_NAME}: cannot read")
    assert (env.folder / MANIFEST_NAME).read_bytes() == before and not (env.folder / "beta.json").exists()


def test_the_catalog_loads_and_says_why_it_could_not_be_synced_when_the_manifest_cannot_be_read(
    env: Env, unreadable_manifest: None
) -> None:
    catalog = load_external_catalog(env.config, LOGGER, env.bundled)

    assert set(catalog.providers) == {"alpha", "beta"}
    assert catalog.folder_error is not None and "cannot read .invoke-manifest.json" in catalog.folder_error


def test_forgetting_a_file_stops_when_the_manifest_cannot_be_read(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    real = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **k: (_ for _ in ()).throw(PermissionError(13, "Access is denied"))
        if self.name == MANIFEST_NAME
        else real(self, *a, **k),
    )

    with pytest.raises(ManifestUnreadable):
        forget_online_file(env.bundled, env.folder, "gamma.json", LOGGER)

    assert (env.folder / "gamma.json").is_file()


def test_a_forget_whose_manifest_cannot_be_written_changes_nothing(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.app.services.external_generation import external_catalog_folder as folder_module

    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    before = (env.folder / MANIFEST_NAME).read_bytes()

    def locked(*_: Any) -> None:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(folder_module, "_write_manifest", locked)

    with pytest.raises(PermissionError):
        forget_online_file(env.bundled, env.folder, "gamma.json", LOGGER)

    assert (env.folder / "gamma.json").is_file() and (env.folder / MANIFEST_NAME).read_bytes() == before


def test_a_forget_whose_delete_fails_leaves_an_official_online_file_that_can_be_removed_again(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    real = Path.unlink

    def locked(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name == "gamma.json":
            raise PermissionError(13, "Access is denied")
        real(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked)
        with pytest.raises(PermissionError):
            forget_online_file(env.bundled, env.folder, "gamma.json", LOGGER)

    assert (env.folder / "gamma.json").is_file() and env.manifest()["gamma.json"]["online"] is True
    assert {s.name: s.kind for s in catalog_file_states(env.bundled, env.folder, LOGGER)}["gamma.json"] == "official"
    forget_online_file(env.bundled, env.folder, "gamma.json", LOGGER)
    assert not (env.folder / "gamma.json").exists() and "gamma.json" not in env.manifest()


# --- revisions are only comparable within one catalog -----------------------------------------------------------------


@pytest.fixture
def fork() -> Iterator[OnlineCatalogServer]:
    server = OnlineCatalogServer()
    yield server
    server.close()


def _installed_from_the_fork(env: Env, fork: OnlineCatalogServer, revision: int = 9) -> None:
    fork.add_file("alpha.json", env.server.doc("alpha", ("m1", "fork"), revision=revision))
    online.check_online_catalog(env.folder, fork.url, LOGGER)
    results = _apply_from(env, fork.url)
    assert results["alpha.json"].outcome == "updated"


def _apply_from(
    env: Env, url: str, files: list[str] | None = None, overwrite: tuple[str, ...] = ()
) -> dict[str, online.UpdateResult]:
    catalog = ExternalCatalog.load(env.folder, LOGGER, "7.1.0")
    results = online.apply_catalog_updates(env.folder, env.bundled, url, LOGGER, catalog, files, overwrite)
    return {result.name: result for result in results}


def _rows_for(env: Env, url: str) -> dict[str, online.CatalogFileRow]:
    cache = read_online_cache(env.folder, url)
    states = catalog_file_states(env.bundled, env.folder, LOGGER)
    return {row.name: row for row in online.file_rows(states, cache.index if cache else None, set(), catalog_url=url)}


def test_a_file_installed_from_a_catalog_records_which_one(env: Env, fork: OnlineCatalogServer) -> None:
    _installed_from_the_fork(env, fork)

    assert env.manifest()["alpha.json"]["catalog_url"] == fork.url
    assert "catalog_url" not in env.manifest()["beta.json"]  # a shipped file has none


def test_a_file_from_another_catalog_is_offered_the_configured_catalogs_lower_revision(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _installed_from_the_fork(env, fork, revision=9)
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "official"), revision=3))
    env.check()

    row = _rows_for(env, env.server.url)["alpha.json"]

    assert (row.status, row.update_source, row.local_revision, row.update_revision) == (
        "update_available",
        "online",
        9,
        3,
    )
    assert _apply_from(env, env.server.url)["alpha.json"].outcome == "updated"
    assert env.read("alpha.json")["revision"] == 3 and env.manifest()["alpha.json"]["catalog_url"] == env.server.url
    assert _rows_for(env, env.server.url)["alpha.json"].status == "current"


def test_a_file_from_another_catalog_is_offered_the_shipped_file_when_that_is_the_newest_source(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _installed_from_the_fork(env, fork, revision=9)
    env.server.publish_index()
    env.check()  # the configured catalog is known (it lists nothing for this file)

    row = _rows_for(env, env.server.url)["alpha.json"]

    assert (row.status, row.update_source, row.update_revision) == ("update_available", "bundled", 1)
    assert _apply_from(env, env.server.url)["alpha.json"].outcome == "updated"
    assert env.read("alpha.json")["revision"] == 1 and "catalog_url" not in env.manifest()["alpha.json"]


def test_a_file_from_another_catalog_that_already_holds_the_sources_bytes_is_up_to_date(
    env: Env, fork: OnlineCatalogServer
) -> None:
    same = env.server.doc("alpha", ("m1", "same"), revision=4)
    fork.add_file("alpha.json", same)
    online.check_online_catalog(env.folder, fork.url, LOGGER)
    _apply_from(env, fork.url)
    env.server.add_file("alpha.json", same)
    env.check()

    row = _rows_for(env, env.server.url)["alpha.json"]

    assert (row.status, row.update_available, row.update_revision) == ("current", False, None)
    assert _apply_from(env, env.server.url, ["alpha.json"])["alpha.json"].outcome == "skipped"


def test_an_edited_file_from_another_catalog_needs_the_explicit_overwrite(env: Env, fork: OnlineCatalogServer) -> None:
    _installed_from_the_fork(env, fork, revision=9)
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "official"), revision=3))
    env.check()
    env.edit("alpha.json")

    skipped = _apply_from(env, env.server.url, ["alpha.json"])["alpha.json"]
    overwritten = _apply_from(env, env.server.url, ["alpha.json"], ("alpha.json",))["alpha.json"]

    assert skipped.outcome == "skipped" and "edited locally" in skipped.message
    assert overwritten.outcome == "updated" and env.read("alpha.json")["revision"] == 3


def test_a_deleted_file_from_another_catalog_is_restored_from_the_configured_catalog(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _installed_from_the_fork(env, fork, revision=9)
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "official"), revision=3))
    env.check()
    (env.folder / "alpha.json").unlink()

    result = _apply_from(env, env.server.url, ["alpha.json"], ("alpha.json",))["alpha.json"]

    assert result.outcome == "added" and env.read("alpha.json")["revision"] == 3


def test_the_startup_sync_does_not_switch_a_file_from_another_catalog(env: Env, fork: OnlineCatalogServer) -> None:
    _installed_from_the_fork(env, fork, revision=2)
    env.ship("alpha.json", env.server.doc("alpha", ("m1", "shipped"), revision=3))  # higher than the fork's

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=env.server.url)

    assert env.read("alpha.json")["revision"] == 2 and env.manifest()["alpha.json"]["catalog_url"] == fork.url


def test_a_file_still_follows_a_higher_shipped_revision_while_its_catalog_is_the_configured_one(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _installed_from_the_fork(env, fork, revision=2)
    env.ship("alpha.json", env.server.doc("alpha", ("m1", "shipped"), revision=3))

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=fork.url)

    assert env.read("alpha.json")["revision"] == 3 and "catalog_url" not in env.manifest()["alpha.json"]


def test_a_file_the_sync_heals_from_the_index_records_that_catalog(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.app.services.external_generation import external_catalog_folder as folder_module

    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "m2"), revision=2))
    env.check()
    real = folder_module._write_manifest
    monkeypatch.setattr(folder_module, "_write_manifest", lambda *_: (_ for _ in ()).throw(PermissionError(13, "no")))
    env.apply(["alpha.json"])
    monkeypatch.setattr(folder_module, "_write_manifest", real)

    env.config.external_models_catalog_url = env.server.url
    load_external_catalog(env.config, LOGGER, env.bundled)

    assert env.manifest()["alpha.json"]["catalog_url"] == env.server.url


# --- the revision an action would install ---------------------------------------------------------------------------------


def test_a_row_names_the_revision_its_action_installs_and_none_when_there_is_no_action(env: Env) -> None:
    env.ship("alpha.json", env.server.doc("alpha", ("m1", "m2"), revision=6))
    env.server.add_file("beta.json", env.server.doc("beta", revision=1))
    env.server.add_file("gamma.json", env.server.doc("gamma", revision=4))
    env.check()

    rows = env.rows()

    assert (rows["alpha.json"].update_source, rows["alpha.json"].update_revision) == ("bundled", 6)
    assert rows["beta.json"].update_revision is None
    assert (rows["gamma.json"].status, rows["gamma.json"].update_revision) == ("new", 4)


def test_a_file_ahead_of_a_stale_index_has_no_update_revision(env: Env) -> None:
    env.ship("alpha.json", env.server.doc("alpha", revision=5))
    sync_official_catalog_files(env.bundled, env.folder, LOGGER, online_url=env.server.url)
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=3))
    env.check()

    row = env.rows()["alpha.json"]

    assert (row.status, row.local_revision, row.online_revision, row.update_revision) == ("current", 5, 3, None)


# --- a restore does not need the network for the shipped file ----------------------------------------------------------


def _restore(env: Env, name: str = "alpha.json", url: str | None = None) -> online.UpdateResult:
    catalog = ExternalCatalog.load(env.folder, LOGGER, "7.1.0")
    return online.restore_catalog_file(env.folder, env.bundled, url or env.server.url, LOGGER, catalog, name, "7.1.0")


def test_a_restore_installs_the_shipped_file_when_the_newer_online_one_cannot_be_reached(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.check()
    (env.folder / "alpha.json").unlink()
    env.server.close()

    result = _restore(env)

    assert result.outcome == "added" and "shipped with Invoke" in result.message
    assert env.read("alpha.json")["revision"] == 1


def test_a_restore_installs_the_shipped_file_when_the_index_is_stale(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.check()
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=3))  # the catalog moved on since the check
    (env.folder / "alpha.json").unlink()

    result = _restore(env)

    assert result.outcome == "added" and env.read("alpha.json")["revision"] == 1


def test_a_restore_installs_the_shipped_file_even_where_an_own_file_defines_its_provider(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.check()
    (env.folder / "alpha.json").rename(env.folder / "my-alpha.json")  # the admin's own file now defines the provider

    result = _restore(env)

    assert result.outcome == "added" and env.read("alpha.json")["revision"] == 1


def test_a_restore_still_refuses_when_the_online_version_fails_and_the_shipped_one_is_older(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "online"), revision=3))
    env.check()
    env.apply(["alpha.json"])
    (env.folder / "alpha.json").unlink()
    env.server.close()

    with pytest.raises(online.OlderRevisionOnly) as refused:
        _restore(env)

    assert (refused.value.installed_revision, refused.value.available_revision) == (3, 1)
    assert "could not be used" in refused.value.reason and not (env.folder / "alpha.json").exists()


def test_a_restore_after_a_fork_installs_the_shipped_file_when_the_configured_catalog_is_unreachable(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _installed_from_the_fork(env, fork, revision=9)
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=3))
    env.check()
    (env.folder / "alpha.json").unlink()
    env.server.close()

    assert _restore(env).outcome == "added" and env.read("alpha.json")["revision"] == 1


# --- after a URL change nothing is downgraded before the new catalog was checked --------------------------------------------


def test_a_file_from_another_catalog_is_not_offered_a_lower_revision_before_the_new_catalog_was_checked(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _installed_from_the_fork(env, fork, revision=9)

    row = _rows_for(env, env.server.url)["alpha.json"]
    results = _apply_from(env, env.server.url)

    assert (row.status, row.update_available, row.update_revision) == ("current", False, None)
    assert results == {} and env.read("alpha.json")["revision"] == 9


def test_a_deleted_file_from_another_catalog_can_be_restored_from_the_shipped_file_before_a_check(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _installed_from_the_fork(env, fork, revision=9)
    (env.folder / "alpha.json").unlink()

    assert _apply_from(env, env.server.url, ["alpha.json"])["alpha.json"].outcome == "added"
    assert env.read("alpha.json")["revision"] == 1


# --- a file nobody could read is not replaced -----------------------------------------------------------------------------


def test_an_overwrite_does_not_replace_a_file_that_cannot_be_read(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.edit("alpha.json", "precious")
    real = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if self == env.folder / "alpha.json":
            raise PermissionError(13, "Access is denied")
        return real(self)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", read_bytes)
        result = env.apply(["alpha.json"], overwrite=("alpha.json",))["alpha.json"]

    assert result.outcome == "skipped" and "cannot be read" in result.message
    assert env.read("alpha.json")["models"][0]["description"] == "precious"


# --- planning reads the manifest the way it writes it ----------------------------------------------------------------------


def test_planning_raises_when_the_manifest_cannot_be_read_but_reading_goes_on(
    env: Env, unreadable_manifest: None
) -> None:
    assert [s.name for s in catalog_file_states(env.bundled, env.folder, LOGGER)] == ["alpha.json", "beta.json"]
    with pytest.raises(ManifestUnreadable):
        catalog_file_states(env.bundled, env.folder, LOGGER, strict=True)
    with pytest.raises(ManifestUnreadable):
        official_providers(env.bundled, env.folder, LOGGER, strict=True)


# --- a provider the admin deleted stays gone when the manifest cannot be read ------------------------------------------------


def test_a_provider_the_admin_deleted_is_not_loaded_from_the_shipped_copy_when_the_manifest_cannot_be_read(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    (env.folder / "alpha.json").unlink()
    load_external_catalog(env.config, LOGGER, env.bundled)  # the sync records the deletion
    with monkeypatch.context() as patch:
        real = Path.read_text
        patch.setattr(
            Path,
            "read_text",
            lambda self, *a, **k: (_ for _ in ()).throw(PermissionError(13, "Access is denied"))
            if self.name == MANIFEST_NAME
            else real(self, *a, **k),
        )
        catalog = load_external_catalog(env.config, LOGGER, env.bundled)

    assert set(catalog.providers) == {"beta"}
    assert catalog.folder_error is not None and "alpha.json" in catalog.folder_error


def test_a_shipped_file_the_sync_could_not_write_is_still_loaded_from_the_shipped_copy(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.app.services.external_generation import external_catalog_folder as folder_module

    (env.folder / "alpha.json").unlink()
    (env.folder / MANIFEST_NAME).unlink()  # nothing says it was deleted on purpose
    real = folder_module.write_atomically

    def locked(path: Path, data: bytes) -> None:
        if path.name == "alpha.json":
            raise PermissionError(13, "Access is denied")
        real(path, data)

    monkeypatch.setattr(folder_module, "write_atomically", locked)

    catalog = load_external_catalog(env.config, LOGGER, env.bundled)

    assert "alpha" in catalog.providers and "alpha.json" in (catalog.folder_error or "")


# --- a shipped file that is missing is a removed file, for the rows too -------------------------------------------------------


def test_a_shipped_file_missing_from_the_folder_is_a_removed_row_not_a_new_one(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", revision=2))
    env.check()
    (env.folder / "alpha.json").unlink()
    (env.folder / MANIFEST_NAME).unlink()  # the sync never wrote it, nothing records it

    row = env.rows()["alpha.json"]

    assert (row.kind, row.status) == ("official_removed", "removed")


# --- a real startup, and what is offered before the configured catalog was checked ---------------------------------------


def _fork_at_2_shipped_at_3(env: Env, fork: OnlineCatalogServer) -> None:
    _installed_from_the_fork(env, fork, revision=2)
    env.ship("alpha.json", env.server.doc("alpha", ("m1", "shipped"), revision=3))
    env.config.external_models_catalog_url = env.server.url  # the URL was switched back; nothing was checked yet


def test_a_startup_load_keeps_a_file_from_another_catalog_before_the_configured_one_was_checked(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _fork_at_2_shipped_at_3(env, fork)

    load_external_catalog(env.config, LOGGER, env.bundled)

    assert env.read("alpha.json")["revision"] == 2 and env.manifest()["alpha.json"]["catalog_url"] == fork.url


def test_a_startup_load_keeps_a_file_from_another_catalog_after_the_configured_one_was_checked(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _fork_at_2_shipped_at_3(env, fork)
    env.server.publish_index()
    env.check()

    load_external_catalog(env.config, LOGGER, env.bundled)

    assert env.read("alpha.json")["revision"] == 2


def test_a_file_from_another_catalog_is_not_offered_a_higher_shipped_revision_before_a_check(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _fork_at_2_shipped_at_3(env, fork)

    row = _rows_for(env, env.server.url)["alpha.json"]

    assert (row.status, row.update_available, row.update_revision) == ("current", False, None)
    assert _apply_from(env, env.server.url) == {}
    assert env.read("alpha.json")["revision"] == 2
    with pytest.raises(online.NoOnlineIndex):
        _apply_from(env, env.server.url, ["alpha.json"])


# --- a removal keeps an edit that is saved while it runs ---------------------------------------------------------------------


def test_a_removal_keeps_an_edit_saved_while_the_manifest_is_written(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.app.services.external_generation import external_catalog_folder as folder_module

    env.server.add_file("gamma.json", env.server.doc("gamma"))
    env.check()
    env.apply(["gamma.json"])
    real = folder_module._write_manifest

    def write_then_edit(*args: Any) -> None:
        real(*args)
        env.edit("gamma.json", "saved meanwhile")

    monkeypatch.setattr(folder_module, "_write_manifest", write_then_edit)

    forget_online_file(env.bundled, env.folder, "gamma.json", LOGGER)

    assert env.read("gamma.json")["models"][0]["description"] == "saved meanwhile"
    assert "gamma.json" not in env.manifest()
    assert {s.name: s.kind for s in catalog_file_states(env.bundled, env.folder, LOGGER)}["gamma.json"] == "user"


# --- a shipped file that is older than the installed revision: restored only on an explicit opt-in -----------------------


def _installed_online_then_blocked(env: Env) -> None:
    """alpha.json is at online revision 2; the catalog then lists revision 3, which needs a newer Invoke. Invoke ships 1."""
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "online"), revision=2))
    env.check()
    assert env.apply(["alpha.json"])["alpha.json"].outcome == "updated"
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "newer"), revision=3), min_invoke_version="9.0.0")
    env.check()


def test_a_restore_refuses_an_older_revision_and_says_which_revisions_are_involved(env: Env) -> None:
    _installed_online_then_blocked(env)
    (env.folder / "alpha.json").unlink()

    with pytest.raises(online.OlderRevisionOnly) as refused:
        _restore(env)

    assert (refused.value.installed_revision, refused.value.available_revision) == (2, 1)
    assert not (env.folder / "alpha.json").exists()
    update = env.apply(["alpha.json"], overwrite=("alpha.json",))["alpha.json"]  # an update never opts in
    assert (update.outcome, update.installed_revision, update.available_revision) == ("failed", 2, 1)
    assert "alpha.json" not in env.apply()


def test_an_opted_in_restore_installs_the_shipped_file_of_a_deleted_one_and_a_later_revision_applies_normally(
    env: Env,
) -> None:
    _installed_online_then_blocked(env)
    (env.folder / "alpha.json").unlink()
    catalog = ExternalCatalog.load(env.folder, LOGGER, "7.1.0")

    result = online.restore_catalog_file(
        env.folder, env.bundled, env.server.url, LOGGER, catalog, "alpha.json", "7.1.0", allow_older=True
    )

    assert result.outcome == "added" and result.replaced_revision == 2
    assert "revision 1" in result.message and "revision 2" in result.message
    assert env.read("alpha.json")["revision"] == 1 and env.manifest()["alpha.json"]["revision"] == 1
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "four"), revision=4))
    env.check()
    assert env.rows()["alpha.json"].update_revision == 4
    assert env.apply(["alpha.json"])["alpha.json"].outcome == "updated" and env.read("alpha.json")["revision"] == 4


def test_an_edited_file_whose_only_update_needs_a_newer_invoke_can_be_restored_with_the_opt_in(env: Env) -> None:
    _installed_online_then_blocked(env)
    env.edit("alpha.json")

    row = env.rows()["alpha.json"]
    assert (row.status, row.kind, row.restore_revision, row.installed_revision) == (
        "needs_newer_invoke",
        "official_modified",
        1,
        2,
    )
    with pytest.raises(online.OlderRevisionOnly):
        _restore(env)
    catalog = ExternalCatalog.load(env.folder, LOGGER, "7.1.0")

    result = online.restore_catalog_file(
        env.folder, env.bundled, env.server.url, LOGGER, catalog, "alpha.json", "7.1.0", allow_older=True
    )

    assert result.outcome == "updated" and result.replaced_revision == 2
    assert env.read("alpha.json")["revision"] == 1


def test_an_opted_in_restore_repairs_a_file_when_the_online_download_fails(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "online"), revision=3))
    env.check()
    assert env.apply(["alpha.json"])["alpha.json"].outcome == "updated"
    (env.folder / "alpha.json").unlink()
    env.server.close()
    catalog = ExternalCatalog.load(env.folder, LOGGER, "7.1.0")

    result = online.restore_catalog_file(
        env.folder, env.bundled, env.server.url, LOGGER, catalog, "alpha.json", "7.1.0", allow_older=True
    )

    assert result.outcome == "added" and env.read("alpha.json")["revision"] == 1


def test_the_sync_and_an_update_of_all_files_leave_a_working_file_at_its_revision_when_only_an_older_one_is_shipped(
    env: Env,
) -> None:
    _installed_online_then_blocked(env)  # recorded 2, shipped 1, the only newer online revision needs a newer Invoke
    before = (env.folder / "alpha.json").read_bytes()
    cache = read_online_cache(env.folder, env.server.url)
    assert cache is not None

    results = env.apply()
    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    assert "alpha.json" not in results and (env.folder / "alpha.json").read_bytes() == before
    assert env.manifest()["alpha.json"]["revision"] == 2


def _deleted_at_2_with_a_usable_3_that_cannot_be_downloaded(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "two"), revision=2))
    env.check()
    assert env.apply(["alpha.json"])["alpha.json"].outcome == "updated"
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "three"), revision=3))
    env.check()
    (env.folder / "alpha.json").unlink()
    # The catalog changed since the check: what is served no longer matches the index.
    env.server.serve("/providers/alpha.json", b'{"other": true}')


def _restore_older(env: Env) -> online.UpdateResult:
    catalog = ExternalCatalog.load(env.folder, LOGGER, "7.1.0")
    return online.restore_catalog_file(
        env.folder, env.bundled, env.server.url, LOGGER, catalog, "alpha.json", "7.1.0", allow_older=True
    )


def test_an_opted_in_restore_that_falls_back_to_an_older_shipped_file_names_both_revisions(env: Env) -> None:
    _deleted_at_2_with_a_usable_3_that_cannot_be_downloaded(env)

    result = _restore_older(env)

    assert (result.outcome, result.revision, result.replaced_revision) == ("added", 1, 2)
    assert "older than revision 2" in result.message and env.manifest()["alpha.json"]["revision"] == 1


def test_a_restore_without_the_opt_in_whose_newer_source_fails_is_the_structured_refusal(env: Env) -> None:
    _deleted_at_2_with_a_usable_3_that_cannot_be_downloaded(env)

    with pytest.raises(online.OlderRevisionOnly) as refused:
        _restore(env)

    assert (refused.value.installed_revision, refused.value.available_revision) == (2, 1)
    assert "could not be used" in refused.value.reason and not (env.folder / "alpha.json").exists()


def test_a_lower_online_revision_is_never_installed_even_with_the_opt_in(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "three"), revision=3))
    env.check()
    assert env.apply(["alpha.json"])["alpha.json"].outcome == "updated"
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "withdrawn"), revision=2))
    env.check()
    (env.folder / "alpha.json").unlink()
    row = env.rows()["alpha.json"]

    with pytest.raises(online.OlderRevisionOnly):
        _restore(env)
    result = _restore_older(env)

    assert row.restore_revision == 1  # the listing names what the restore writes, not the withdrawn 2
    assert (result.revision, result.replaced_revision) == (1, 3) and "shipped" in result.message
    assert env.read("alpha.json")["revision"] == 1


def test_the_listing_offers_no_restore_that_no_route_can_do(env: Env) -> None:
    env.server.add_file("gamma.json", env.server.doc("gamma", ("g1",), revision=2))
    env.check()
    assert env.apply(["gamma.json"])["gamma.json"].outcome == "added"
    env.server.add_file("gamma.json", env.server.doc("gamma", ("g1", "older"), revision=1))
    env.check()
    gamma = env.rows()["gamma.json"]
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "two"), revision=2))
    env.check()
    assert env.apply(["alpha.json"])["alpha.json"].outcome == "updated"
    (env.folder / "alpha.json").unlink()
    (env.folder / CACHE_NAME).unlink()  # no index is stored: an older shipped file cannot be weighed against it

    # An online-added file whose only source is a lower online revision, and a removed file that needs the index.
    assert gamma.restore_revision is None
    assert env.rows()["alpha.json"].restore_revision is None


def test_an_untouched_file_with_an_unreadable_index_entry_has_nothing_to_restore(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "two"), revision=2))
    env.check()
    assert env.apply(["alpha.json"])["alpha.json"].outcome == "updated"
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "two"), revision=2), min_invoke_version="soon")
    env.check()

    row = env.rows()["alpha.json"]

    assert (row.status, row.restore_revision) == ("broken", None)


# --- the same bytes at another catalog URL ----------------------------------------------------------------------------------


def test_a_file_that_holds_the_bytes_the_configured_catalog_lists_is_recorded_as_from_it(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _installed_from_the_fork(env, fork, revision=2)
    assert env.manifest()["alpha.json"]["catalog_url"] == fork.url
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "fork"), revision=2))  # a mirror: the same bytes
    cache = env.check()

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)
    assert env.manifest()["alpha.json"]["catalog_url"] == env.server.url

    env.ship("alpha.json", env.server.doc("alpha", ("m1", "shipped"), revision=5))  # a newer Invoke
    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    assert env.read("alpha.json")["revision"] == 5


def test_a_file_is_never_recorded_as_from_a_catalog_whose_index_lists_other_bytes(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _installed_from_the_fork(env, fork, revision=2)
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "different"), revision=2))
    cache = env.check()

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    assert env.manifest()["alpha.json"]["catalog_url"] == fork.url


def test_one_sync_heals_an_online_updated_shipped_file_after_the_manifest_was_lost(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "two"), revision=2))
    env.check()
    assert env.apply(["alpha.json"])["alpha.json"].outcome == "updated"
    (env.folder / MANIFEST_NAME).unlink()
    cache = read_online_cache(env.folder, env.server.url)
    assert cache is not None

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    state = {s.name: s for s in catalog_file_states(env.bundled, env.folder, LOGGER)}["alpha.json"]
    assert (state.kind, state.recorded_revision) == ("official", 2)


def test_a_file_is_not_adopted_under_a_revision_its_bytes_do_not_carry(env: Env, fork: OnlineCatalogServer) -> None:
    _installed_from_the_fork(env, fork, revision=2)
    env.server.add_file("alpha.json", (env.folder / "alpha.json").read_bytes(), revision=99)  # a wrong index
    cache = env.check()
    env.ship("alpha.json", env.server.doc("alpha", ("m1", "shipped"), revision=5))

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    assert env.manifest()["alpha.json"]["catalog_url"] == fork.url and env.manifest()["alpha.json"]["revision"] == 2


def test_moving_a_file_to_the_catalog_that_lists_its_bytes_lets_a_higher_shipped_revision_apply_in_the_same_sync(
    env: Env, fork: OnlineCatalogServer
) -> None:
    _installed_from_the_fork(env, fork, revision=2)
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "fork"), revision=2))  # a mirror: the same bytes
    cache = env.check()
    env.ship("alpha.json", env.server.doc("alpha", ("m1", "shipped"), revision=5))  # a newer Invoke

    sync_official_catalog_files(env.bundled, env.folder, LOGGER, cache.index, online_url=env.server.url)

    assert env.read("alpha.json")["revision"] == 5


def test_an_edited_file_with_an_unreadable_index_entry_can_still_be_restored(env: Env) -> None:
    env.server.add_file("alpha.json", env.server.doc("alpha", ("m1", "two"), revision=2), min_invoke_version="soon")
    env.check()
    env.edit("alpha.json")

    row = env.rows()["alpha.json"]
    result = _restore(env)

    assert (row.status, row.kind, row.restore_revision) == ("broken", "official_modified", 1)
    assert result.outcome == "updated" and env.read("alpha.json")["revision"] == 1
