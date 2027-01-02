import hashlib
import json
import logging
import os
import stat
import sys
from pathlib import Path

import pytest

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.external_generation.external_catalog_folder import (
    MANIFEST_NAME,
    CatalogFileState,
    bundled_providers,
    catalog_file_states,
    install_official_file,
    load_external_catalog,
    restore_official_file,
    sync_official_catalog_files,
)

LOGGER = logging.getLogger("test")
CATALOG_URL = "https://catalog.test/"


def _provider_file(
    provider_id: str, model_ids: tuple[str, ...] = ("m1",), description: str = "d", revision: int = 1
) -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "revision": revision,
            "provider": {
                "id": provider_id,
                "name": provider_id.title(),
                "protocol": "openai_images",
                "base_url": "https://api.example.test",
            },
            "models": [
                {
                    "provider_model_id": model_id,
                    "name": model_id,
                    "description": description,
                    "capabilities": {"modes": ["txt2img"]},
                }
                for model_id in model_ids
            ],
        },
        indent=2,
    )


@pytest.fixture
def bundled(tmp_path: Path) -> Path:
    directory = tmp_path / "bundled"
    directory.mkdir()
    (directory / "alpha.json").write_text(_provider_file("alpha"), encoding="utf-8")
    (directory / "beta.json").write_text(_provider_file("beta"), encoding="utf-8")
    return directory


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return tmp_path / "root" / "external_models"


def _manifest(folder: Path) -> dict:
    return json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _kinds(bundled: Path, folder: Path) -> dict[str, str]:
    return {state.name: state.kind for state in catalog_file_states(bundled, folder, LOGGER)}


def test_the_first_sync_copies_every_official_file_and_records_it(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert sorted(path.name for path in folder.glob("[a-z]*.json")) == ["alpha.json", "beta.json"]
    assert (folder / "alpha.json").read_bytes() == (bundled / "alpha.json").read_bytes()
    assert _manifest(folder)["files"]["alpha.json"]["removed"] is False
    assert _kinds(bundled, folder) == {"alpha.json": "official", "beta.json": "official"}


def test_an_untouched_official_file_follows_a_newer_bundled_file(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("m1", "m2"), revision=2), encoding="utf-8")

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert json.loads((folder / "alpha.json").read_text(encoding="utf-8"))["models"][1]["provider_model_id"] == "m2"
    assert _kinds(bundled, folder)["alpha.json"] == "official"


def test_an_edited_official_file_is_kept_and_reports_the_update(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "alpha.json").write_text(_provider_file("alpha", description="mine"), encoding="utf-8")
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("m1", "m2"), revision=2), encoding="utf-8")

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert "mine" in (folder / "alpha.json").read_text(encoding="utf-8")
    assert catalog_file_states(bundled, folder, LOGGER)[0] == CatalogFileState(
        "alpha.json",
        "official_modified",
        update_available=True,
        local_revision=1,
        recorded_revision=1,
        bundled_revision=2,
        sha256=_sha(folder / "alpha.json"),
        bundled_sha256=_sha(bundled / "alpha.json"),
    )


def test_an_edited_official_file_without_a_newer_bundled_file_has_no_update(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "alpha.json").write_text(_provider_file("alpha", description="mine"), encoding="utf-8")

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert catalog_file_states(bundled, folder, LOGGER)[0] == CatalogFileState(
        "alpha.json",
        "official_modified",
        local_revision=1,
        recorded_revision=1,
        bundled_revision=1,
        sha256=_sha(folder / "alpha.json"),
        bundled_sha256=_sha(bundled / "alpha.json"),
    )


def test_an_official_file_the_admin_deleted_stays_deleted(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "alpha.json").unlink()

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert not (folder / "alpha.json").exists()
    assert _manifest(folder)["files"]["alpha.json"]["removed"] is True
    assert _kinds(bundled, folder) == {"alpha.json": "official_removed", "beta.json": "official"}


def test_restoring_brings_back_a_deleted_file_and_overwrites_an_edited_one(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "alpha.json").unlink()
    (folder / "beta.json").write_text(_provider_file("beta", description="mine"), encoding="utf-8")
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    states = {s.name: s for s in catalog_file_states(bundled, folder, LOGGER)}

    restore_official_file(bundled, folder, "alpha.json", LOGGER, expected_sha256=states["alpha.json"].sha256)
    restore_official_file(bundled, folder, "beta.json", LOGGER, expected_sha256=states["beta.json"].sha256)

    assert (folder / "alpha.json").read_bytes() == (bundled / "alpha.json").read_bytes()
    assert (folder / "beta.json").read_bytes() == (bundled / "beta.json").read_bytes()
    assert _kinds(bundled, folder) == {"alpha.json": "official", "beta.json": "official"}


def test_only_files_invoke_ships_can_be_restored(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "mine.json").write_text("{}", encoding="utf-8")

    with pytest.raises(KeyError):
        restore_official_file(bundled, folder, "mine.json", LOGGER, expected_sha256=None)
    with pytest.raises(KeyError):
        restore_official_file(bundled, folder, "../escape.json", LOGGER, expected_sha256=None)


def test_an_official_file_invoke_no_longer_ships_is_removed_when_untouched(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (bundled / "beta.json").unlink()

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert not (folder / "beta.json").exists()
    assert "beta.json" not in _manifest(folder)["files"]


def test_an_edited_official_file_invoke_no_longer_ships_becomes_the_admins_own(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "beta.json").write_text(_provider_file("beta", description="mine"), encoding="utf-8")
    (bundled / "beta.json").unlink()

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert "mine" in (folder / "beta.json").read_text(encoding="utf-8")
    assert "beta.json" not in _manifest(folder)["files"]
    assert _kinds(bundled, folder)["beta.json"] == "user"


def test_the_admins_own_files_are_never_touched(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    mine = folder / "alpha-meine.json"
    mine.write_text('{"schema_version": 1, "models": []}', encoding="utf-8")

    (bundled / "alpha.json").write_text(_provider_file("alpha", ("m1", "m2")), encoding="utf-8")
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert mine.read_text(encoding="utf-8") == '{"schema_version": 1, "models": []}'
    assert _kinds(bundled, folder)["alpha-meine.json"] == "user"


@pytest.mark.parametrize("broken", ["not json", "[]", '{"version": 1, "files": {"alpha.json": {"sha256": 5}}}'])
def test_a_corrupt_manifest_is_rebuilt_and_no_edit_is_ever_overwritten(
    bundled: Path, folder: Path, broken: str
) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "alpha.json").write_text(_provider_file("alpha", description="mine"), encoding="utf-8")
    (folder / MANIFEST_NAME).write_text(broken, encoding="utf-8")

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert "mine" in (folder / "alpha.json").read_text(encoding="utf-8")
    assert _kinds(bundled, folder) == {"alpha.json": "official_modified", "beta.json": "official"}
    # A file that differs from the bundled one has no known origin, so any newer bundled file is offered.
    assert catalog_file_states(bundled, folder, LOGGER)[0].update_available is True


def test_a_lost_manifest_counts_files_equal_to_the_bundled_ones_as_official(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / MANIFEST_NAME).unlink()

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert _kinds(bundled, folder) == {"alpha.json": "official", "beta.json": "official"}


def test_a_file_of_the_admin_with_the_name_of_a_newly_shipped_file_is_not_overwritten(
    bundled: Path, folder: Path
) -> None:
    folder.mkdir(parents=True)
    (folder / "alpha.json").write_text(_provider_file("alpha", description="mine"), encoding="utf-8")

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert "mine" in (folder / "alpha.json").read_text(encoding="utf-8")
    assert _kinds(bundled, folder)["alpha.json"] == "official_modified"


def test_loading_syncs_the_folder_and_loads_the_catalog_from_it(bundled: Path, tmp_path: Path) -> None:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"

    catalog = load_external_catalog(config, LOGGER, bundled)

    assert (tmp_path / "root" / "external_models" / "alpha.json").exists()
    assert set(catalog.providers) == {"alpha", "beta"}


def test_a_model_of_the_admins_file_overrides_the_official_model(bundled: Path, tmp_path: Path) -> None:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    load_external_catalog(config, LOGGER, bundled)
    folder = config.external_models_path
    (folder / "alpha-meine.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider_id": "alpha",
                "models": [
                    {
                        "provider_model_id": "m1",
                        "name": "Mine",
                        "description": "mine",
                        "capabilities": {"modes": ["txt2img"]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    catalog = load_external_catalog(config, LOGGER, bundled)

    model = catalog.get_model("alpha", "m1")
    assert model is not None and (model.name, model.file, model.overrides) == ("Mine", "alpha-meine.json", "alpha.json")
    assert [(m.file, m.overridden_by) for m in catalog.overridden] == [("alpha.json", "alpha-meine.json")]


def test_an_edited_official_file_keeps_its_rank_so_the_admins_file_overrides_it_without_conflict(
    bundled: Path, tmp_path: Path
) -> None:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    load_external_catalog(config, LOGGER, bundled)
    folder = config.external_models_path
    (folder / "alpha.json").write_text(_provider_file("alpha", description="edited"), encoding="utf-8")
    (folder / "alpha-meine.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider_id": "alpha",
                "models": [
                    {
                        "provider_model_id": "m1",
                        "name": "Mine",
                        "description": "mine",
                        "capabilities": {"modes": ["txt2img"]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    catalog = load_external_catalog(config, LOGGER, bundled)

    assert catalog.errors == []
    model = catalog.get_model("alpha", "m1")
    assert model is not None and (model.name, model.file, model.overrides) == ("Mine", "alpha-meine.json", "alpha.json")
    assert [(m.file, m.overridden_by) for m in catalog.overridden] == [("alpha.json", "alpha-meine.json")]


def test_a_file_equal_to_the_shipped_one_is_official_whatever_the_manifest_says(bundled: Path, folder: Path) -> None:
    """An interrupted sync wrote the new file but not the manifest; an edit can also equal the new version."""
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("m1", "m2"), revision=2), encoding="utf-8")
    (folder / "alpha.json").write_bytes((bundled / "alpha.json").read_bytes())
    # The manifest still holds the hash of the old version.
    assert _kinds(bundled, folder)["alpha.json"] == "official"

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("m1", "m2", "m3"), revision=3), encoding="utf-8")
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert "m3" in (folder / "alpha.json").read_text(encoding="utf-8")
    assert _kinds(bundled, folder)["alpha.json"] == "official"


def test_a_removed_official_file_that_reappears_equal_to_the_shipped_one_is_official_again(
    bundled: Path, folder: Path
) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "alpha.json").unlink()
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "alpha.json").write_bytes((bundled / "alpha.json").read_bytes())

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert _manifest(folder)["files"]["alpha.json"]["removed"] is False
    assert _kinds(bundled, folder)["alpha.json"] == "official"


def test_one_file_that_cannot_be_synced_does_not_stop_the_others_or_the_manifest(bundled: Path, folder: Path) -> None:
    folder.mkdir(parents=True)
    (folder / "alpha.json").mkdir()  # a directory where a file belongs

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert (folder / "beta.json").read_bytes() == (bundled / "beta.json").read_bytes()
    assert "beta.json" in _manifest(folder)["files"]
    # The shipped file that could not be written is listed as removed, so it can be restored once the folder works.
    states = {state.name: state for state in catalog_file_states(bundled, folder, LOGGER)}
    assert {n: s.kind for n, s in states.items()} == {"alpha.json": "official_removed", "beta.json": "official"}
    assert states["alpha.json"].untracked and not states["beta.json"].untracked


def test_without_a_manifest_files_equal_to_the_shipped_ones_are_official_even_if_the_sync_failed(
    bundled: Path, folder: Path
) -> None:
    folder.mkdir(parents=True)
    for name in ("alpha.json", "beta.json"):
        (folder / name).write_bytes((bundled / name).read_bytes())

    assert _kinds(bundled, folder) == {"alpha.json": "official", "beta.json": "official"}


def test_an_unreadable_file_is_an_error_of_that_file_and_never_an_exception(
    bundled: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    load_external_catalog(config, LOGGER, bundled)
    folder = config.external_models_path
    original_read_bytes, original_read_text = Path.read_bytes, Path.read_text

    def locked(original):
        def read(self: Path, *args, **kwargs):
            if self.parent == folder and self.name == "alpha.json":
                raise PermissionError(13, "locked by another process")
            return original(self, *args, **kwargs)

        return read

    monkeypatch.setattr(Path, "read_bytes", locked(original_read_bytes))
    monkeypatch.setattr(Path, "read_text", locked(original_read_text))

    catalog = load_external_catalog(config, LOGGER, bundled)
    states = {s.name: s for s in catalog_file_states(bundled, folder, LOGGER)}

    assert set(catalog.providers) == {"beta"}
    assert [(e.file, e.location) for e in catalog.errors] == [("alpha.json", "$")]
    assert "cannot read file" in catalog.errors[0].message
    assert states["alpha.json"].kind == "official_modified" and states["beta.json"].kind == "official"


def test_a_folder_that_cannot_be_used_falls_back_to_the_shipped_catalog_read_only(
    bundled: Path, tmp_path: Path
) -> None:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    config._root.mkdir()
    config.external_models_path.write_text("not a folder", encoding="utf-8")

    catalog = load_external_catalog(config, LOGGER, bundled)

    assert set(catalog.providers) == {"alpha", "beta"}
    assert catalog.folder_error is not None and "read-only" in catalog.folder_error


def test_a_fresh_root_does_not_warn_about_a_manifest(
    bundled: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"

    with caplog.at_level(logging.INFO, logger="test"):
        load_external_catalog(config, LOGGER, bundled)

    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_a_corrupt_manifest_is_a_warning_and_a_lost_one_beside_files_only_a_note(
    bundled: Path, folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / MANIFEST_NAME).write_text("not json", encoding="utf-8")

    with caplog.at_level(logging.INFO, logger="test"):
        sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert [r.levelno for r in caplog.records if "manifest" in r.getMessage()] == [logging.WARNING, logging.INFO]


def test_a_user_file_cannot_take_the_id_of_a_provider_whose_official_file_was_deleted(
    bundled: Path, tmp_path: Path
) -> None:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    load_external_catalog(config, LOGGER, bundled)
    folder = config.external_models_path
    (folder / "alpha.json").unlink()
    (folder / "community.json").write_text(_provider_file("alpha"), encoding="utf-8")

    catalog = load_external_catalog(config, LOGGER, bundled)

    assert set(catalog.providers) == {"beta"}
    assert [(e.file, e.location) for e in catalog.errors] == [("community.json", "provider.id")]


def test_a_broken_official_file_tells_its_providers_models_why(bundled: Path, tmp_path: Path) -> None:
    from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities

    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    load_external_catalog(config, LOGGER, bundled)
    (config.external_models_path / "alpha.json").write_text("{ broken", encoding="utf-8")

    catalog = load_external_catalog(config, LOGGER, bundled)
    record = ExternalApiModelConfig(
        key="k",
        name="m1",
        provider_id="alpha",
        provider_model_id="m1",
        capabilities=ExternalModelCapabilities(modes=["txt2img"]),
    )

    assert catalog.apply_to_config(record).definition_error.startswith("alpha.json: $")


def test_a_folder_that_cannot_be_written_loads_the_shipped_files_read_only_and_says_so(
    bundled: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.app.services.external_generation import external_catalog_folder as module

    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    config.external_models_path.mkdir(parents=True)
    monkeypatch.setattr(module, "write_atomically", lambda *_: (_ for _ in ()).throw(PermissionError(13, "read-only")))

    catalog = load_external_catalog(config, LOGGER, bundled)

    assert set(catalog.providers) == {"alpha", "beta"}
    assert catalog.folder_error is not None
    assert "alpha.json: read-only" in catalog.folder_error
    assert "alpha.json, beta.json loaded from the shipped copy, read-only" in catalog.folder_error
    assert catalog.errors == []


def test_a_file_the_admin_deleted_is_not_brought_back_from_the_shipped_copy(bundled: Path, tmp_path: Path) -> None:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    load_external_catalog(config, LOGGER, bundled)
    (config.external_models_path / "alpha.json").unlink()

    catalog = load_external_catalog(config, LOGGER, bundled)

    assert set(catalog.providers) == {"beta"}
    assert catalog.folder_error is None


def test_a_file_that_cannot_be_updated_is_reported_but_the_folder_copy_stays(
    bundled: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.app.services.external_generation import external_catalog_folder as module

    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    load_external_catalog(config, LOGGER, bundled)
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("m1", "m2"), revision=2), encoding="utf-8")
    monkeypatch.setattr(module, "write_atomically", lambda *_: (_ for _ in ()).throw(PermissionError(13, "locked")))

    catalog = load_external_catalog(config, LOGGER, bundled)

    assert set(catalog.providers) == {"alpha", "beta"}
    assert catalog.folder_error is not None and "alpha.json: locked" in catalog.folder_error
    assert "loaded from the shipped copy" not in catalog.folder_error


# --- revisions -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("bundled_revision", "replaced"), [(2, True), (1, False), (0, False)])
def test_an_untouched_file_is_replaced_only_by_a_higher_bundled_revision(
    bundled: Path, folder: Path, bundled_revision: int, replaced: bool
) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    # Starts from revision 1; a lower one is what an older Invoke ships after the file was updated online.
    (bundled / "alpha.json").write_text(
        _provider_file("alpha", ("m1", "m2"), revision=bundled_revision), encoding="utf-8"
    )

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert ("m2" in (folder / "alpha.json").read_text(encoding="utf-8")) is replaced
    assert _manifest(folder)["files"]["alpha.json"]["revision"] == (bundled_revision if replaced else 1)


def test_a_file_updated_online_is_not_downgraded_by_an_older_bundled_file(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    update = _provider_file("alpha", ("m1", "m2"), revision=3).encode("utf-8")
    install_official_file(
        folder,
        "alpha.json",
        update,
        expected_sha256=_sha(folder / "alpha.json"),
        revision=3,
        online_provider=None,
        catalog_url=None,
        logger=LOGGER,
    )
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("m1", "m3"), revision=2), encoding="utf-8")

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert (folder / "alpha.json").read_bytes() == update
    assert _kinds(bundled, folder)["alpha.json"] == "official"


def test_a_bundled_file_of_the_same_revision_but_other_content_does_not_replace_the_file(
    bundled: Path, folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    original = (folder / "alpha.json").read_bytes()
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("m1", "m2")), encoding="utf-8")

    with caplog.at_level(logging.DEBUG, logger="test"):
        sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert (folder / "alpha.json").read_bytes() == original
    assert [r.levelno for r in caplog.records if "same revision" in r.getMessage()] == [logging.DEBUG]


def test_a_manifest_from_before_revisions_takes_the_revision_of_an_untouched_file_and_zero_for_an_edited_one(
    bundled: Path, folder: Path
) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "beta.json").write_text(_provider_file("beta", description="mine", revision=5), encoding="utf-8")
    manifest = _manifest(folder)
    for entry in manifest["files"].values():
        del entry["revision"]
    (folder / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    states = {s.name: s for s in catalog_file_states(bundled, folder, LOGGER)}

    assert (states["alpha.json"].kind, states["alpha.json"].recorded_revision) == ("official", 1)
    assert (states["beta.json"].kind, states["beta.json"].recorded_revision) == ("official_modified", 0)


@pytest.mark.parametrize("revision", [0, -1, "2", 1.5, True, None])
def test_a_file_with_an_invalid_revision_is_an_error_of_that_file(
    bundled: Path, tmp_path: Path, revision: object
) -> None:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    load_external_catalog(config, LOGGER, bundled)
    document = json.loads((config.external_models_path / "alpha.json").read_text(encoding="utf-8"))
    document["revision"] = revision
    (config.external_models_path / "alpha.json").write_text(json.dumps(document), encoding="utf-8")

    catalog = load_external_catalog(config, LOGGER, bundled)

    if revision is None:  # an own file or an older official one may omit it
        assert catalog.errors == [] and "alpha" in catalog.providers
    else:
        assert [(e.file, e.location) for e in catalog.errors] == [("alpha.json", "revision")]
        assert "alpha" not in catalog.providers


def test_an_own_file_does_not_need_a_revision(bundled: Path, tmp_path: Path) -> None:
    config = InvokeAIAppConfig()
    config._root = tmp_path / "root"
    load_external_catalog(config, LOGGER, bundled)
    document = json.loads(_provider_file("mine"))
    del document["revision"]
    (config.external_models_path / "mine.json").write_text(json.dumps(document), encoding="utf-8")

    catalog = load_external_catalog(config, LOGGER, bundled)

    assert catalog.errors == [] and "mine" in catalog.providers


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX file modes")
def test_catalog_files_get_the_usual_mode_and_keep_the_one_they_have(bundled: Path, folder: Path) -> None:
    previous = os.umask(0o022)
    try:
        sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
        assert stat.S_IMODE((folder / "alpha.json").stat().st_mode) == 0o644

        (folder / "alpha.json").chmod(0o664)
        (bundled / "alpha.json").write_text(_provider_file("alpha", ("m1", "m2"), revision=2), encoding="utf-8")
        sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

        assert "m2" in (folder / "alpha.json").read_text(encoding="utf-8")
        assert stat.S_IMODE((folder / "alpha.json").stat().st_mode) == 0o664
    finally:
        os.umask(previous)


def test_a_read_only_official_file_leaves_no_temporary_files(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    target = folder / "alpha.json"
    target.chmod(stat.S_IREAD)
    (bundled / "alpha.json").write_text(_provider_file("alpha", ("m1", "m2"), revision=2), encoding="utf-8")
    try:
        failures = sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

        assert list(folder.glob("*.tmp")) + list(folder.glob(".*.tmp")) == []
        # Windows refuses to replace a read-only file; elsewhere the folder's permissions decide.
        assert bool(failures) == (sys.platform == "win32")
    finally:
        target.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_a_manifest_saved_with_a_byte_order_mark_still_remembers_a_deleted_file(bundled: Path, folder: Path) -> None:
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    (folder / "beta.json").unlink()
    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)
    manifest = folder / MANIFEST_NAME
    manifest.write_bytes(b"\xef\xbb\xbf" + manifest.read_bytes())

    sync_official_catalog_files(bundled, folder, LOGGER, online_url=CATALOG_URL)

    assert not (folder / "beta.json").exists()


def test_a_shipped_file_with_a_byte_order_mark_still_names_its_provider(bundled: Path) -> None:
    path = bundled / "alpha.json"
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())

    assert bundled_providers(bundled) == {"alpha.json": "alpha", "beta.json": "beta"}
