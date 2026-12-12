"""`load_config_from_root`, the maintenance scripts' reader of an install's configuration."""

from pathlib import Path

import pytest

from invokeai.app.services.config.config_default import load_config_from_root


def test_an_explicit_config_file_that_vanishes_mid_load_never_yields_the_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = (tmp_path / "alternate.yaml").resolve()
    explicit.write_text('schema_version: "4.0.3"\ndb_dir: alternate-db\n')
    real_exists = Path.exists

    def exists_then_vanish(path: Path, *args: object, **kwargs: object) -> bool:
        found = real_exists(path)
        if path == explicit and found:
            # The file is removed right after a check saw it.
            path.unlink()
        return found

    monkeypatch.setattr(Path, "exists", exists_then_vanish)

    try:
        config = load_config_from_root(tmp_path, Path("alternate.yaml"))
    except FileNotFoundError:
        return
    # Defaults would name another database.
    assert config.db_dir == Path("alternate-db")


def test_a_missing_explicit_config_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_config_from_root(tmp_path, Path("missing.yaml"))


def test_a_missing_root_config_file_gives_the_defaults(tmp_path: Path) -> None:
    assert load_config_from_root(tmp_path).db_dir == Path("databases")
