import hashlib
import json
import stat
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from invokeai.app.util.transfer import transfer_archive
from invokeai.app.util.transfer.transfer_archive import preflight_export, read_archive, stage_archive, write_archive


def _model(path: Path) -> dict:
    return {
        "kind": "model",
        "name": path.stem,
        "base": "sdxl",
        "type": "main",
        "key": path.stem,
        "hash": "blake3:1",
        "path": path,
    }


def _workflow() -> dict:
    document = {
        "name": "A sketch",
        "author": "Illustrator",
        "notes": "",
        "tags": "",
        "version": "1.0",
        "contact": "",
        "description": "",
        "exposedFields": [],
        "meta": {"version": "3.0.0", "category": "user"},
        "nodes": [],
        "edges": [],
    }
    return {
        "kind": "workflow",
        "origin": "Project A",
        "source_id": "project:a:1",
        "name": "A sketch",
        "workflow": document,
    }


def test_portable_zip_and_selective_staging(tmp_path: Path):
    directory = tmp_path / "diffusers"
    (directory / "unet").mkdir(parents=True)
    (directory / "unet" / "config.json").write_bytes(b"{}")
    weights = b"w" * (2**21 + 5)
    (directory / "unet" / "diffusion_pytorch_model.safetensors").write_bytes(weights)
    (directory / ".env").write_text("SECRET")
    (directory / "credentials.json").write_text("SECRET")
    single = tmp_path / "Other.gguf"
    single.write_bytes(b"GGUF")
    path = tmp_path / "transfer.zip"
    write_archive(path, [_workflow(), {**_model(directory), "source": "SECRET"}, _model(single)], print)
    assert b"SECRET" not in path.read_bytes()
    assert str(tmp_path).encode() not in path.read_bytes()

    workflow, folder, other = read_archive(path)
    assert workflow["workflow"] == _workflow()["workflow"]
    assert folder["size"] == len(weights) + 2
    assert "path" not in folder
    assert other["files"] == {"Other.gguf": hashlib.sha256(b"GGUF").hexdigest()}
    stage = tmp_path / "stage"
    stage.mkdir()
    stage_archive(path, [folder, workflow], stage, print)
    assert (folder["path"] / "unet" / "diffusion_pytorch_model.safetensors").read_bytes() == weights
    assert (folder["path"] / "unet" / "config.json").read_bytes() == b"{}"
    assert not list(stage.rglob("Other.gguf"))
    stage2 = tmp_path / "stage2"
    stage2.mkdir()
    stage_archive(path, [other], stage2, print)
    assert other["path"].name == "Other.gguf"
    assert other["path"].read_bytes() == b"GGUF"


def test_model_folder_preserves_loader_assets_without_collecting_arbitrary_sidecars(tmp_path: Path):
    model = tmp_path / "pipeline"
    model.mkdir()
    assets = {
        "weights.safetensors",
        "adapter_config.json",
        "quantization_config.json",
        "image_encoder.txt",
        "feature_extractor_config.json",
        "tokenizer/chat_template.jinja",
        "tokenizer/tekken.json",
        "tokenizer/tokenizer.json.gz",
        "tokenizer/tokenizer.1.json",
        "tokenizer/tokenizer.4.51.3.json",
    }
    (model / "tokenizer").mkdir()
    for name in assets | {"other.jinja", "tokenizer.secrets.json", "private.txt", "other.json.gz"}:
        (model / name).write_bytes(name.encode())
    path = tmp_path / "transfer.zip"
    write_archive(path, [_model(model)], print)
    selected = read_archive(path)
    stage = tmp_path / "stage"
    stage.mkdir()
    stage_archive(path, selected, stage, print)
    root = selected[0]["path"]
    restored = {file.relative_to(root).as_posix(): file.read_bytes() for file in root.rglob("*") if file.is_file()}
    assert restored == {name: name.encode() for name in assets}


def test_export_never_overwrites_an_existing_file_or_leaves_a_cancelled_zip(tmp_path: Path):
    path = tmp_path / "out.zip"
    path.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        write_archive(path, [_workflow()], print)
    assert path.read_bytes() == b"keep"

    def cancel(message: str):
        raise KeyboardInterrupt

    partial = tmp_path / "partial.zip"
    with pytest.raises(KeyboardInterrupt):
        write_archive(partial, [_workflow()], cancel)
    assert not partial.exists()


def test_preflight_skips_model_with_case_colliding_paths_before_export(tmp_path: Path, monkeypatch):
    invalid = tmp_path / "pipeline"
    colliding = [invalid / folder / "model.safetensors" for folder in ("weights.safetensors", "Weights.safetensors")]
    valid_path = tmp_path / "valid.safetensors"
    valid_path.write_bytes(b"v")
    valid = _model(valid_path)
    invalid_item = _model(invalid)
    path = tmp_path / "transfer.zip"
    monkeypatch.setattr(
        transfer_archive,
        "_model_files",
        lambda root: iter(colliding if root == invalid else [valid_path]),
    )

    selected = preflight_export(path, [invalid_item, valid], print)
    assert selected == [valid]
    write_archive(path, selected, print)
    assert [item["name"] for item in read_archive(path)] == ["valid"]


def test_export_refuses_links_to_unrelated_model_files(tmp_path: Path):
    source = tmp_path / "unsafe"
    source.mkdir()
    outside = tmp_path / "elsewhere"
    outside.write_bytes(b"secret")
    try:
        (source / "model.safetensors").symlink_to(outside)
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(ValueError):
        write_archive(tmp_path / "output.zip", [_model(source)], print)
    assert not (tmp_path / "output.zip").exists()


def _rewrite(path: Path, update):
    with ZipFile(path) as archive:
        entries = {member: archive.read(member) for member in archive.namelist()}
    manifest = json.loads(entries.pop("manifest.json"))
    update(manifest, entries)
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, data in entries.items():
            archive.writestr(name, data)


@pytest.mark.parametrize(
    "name",
    [
        "../outside.safetensors",
        "C:drive.gguf",
        "/abs.gguf",
        "a\\a.gguf",
        "a/NUL .gguf",
        "a/.. /x.gguf",
        "a/x:stream.gguf",
        "a/x.pt",
        "a/foo.py",
        "a/credentials.json",
    ],
)
def test_manifest_paths_are_untrusted_even_with_matching_members(tmp_path: Path, name: str):
    model = tmp_path / "file.safetensors"
    model.write_bytes(b"w")
    path = tmp_path / "transfer.zip"
    write_archive(path, [_model(model)], print)

    def substitute(manifest, entries):
        files = manifest["items"][0]["files"]
        files[name] = files.pop(model.name)
        member, data = entries.popitem()
        entries[member.removesuffix(model.name) + name] = data

    _rewrite(path, substitute)
    with pytest.raises(ValueError):
        read_archive(path)


@pytest.mark.parametrize("issue", ["link", "compressed", "extra", "duplicate", "malformed", "default", "checksum"])
def test_refuses_invalid_archives_before_staging(tmp_path: Path, issue: str):
    path = tmp_path / "transfer.zip"
    write_archive(path, [_workflow()], print)

    def damage(manifest, entries):
        name, data = entries.popitem()
        if issue in {"default", "malformed"}:
            body = json.loads(data)
            if issue == "default":
                body["meta"]["category"] = "default"
            else:
                body["nodes"] = [{}]
            data = json.dumps(body).encode()
            manifest["items"][0]["sha256"] = hashlib.sha256(data).hexdigest()
        if issue == "checksum":
            data = data.replace(b"Illustrator", b"Impostor")
        if issue == "extra":
            entries["payload"] = b"unlisted"
        entry = ZipInfo(name)
        if issue == "link":
            entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        elif issue == "compressed":
            entry.compress_type = ZIP_DEFLATED
        entries[entry] = data

    _rewrite(path, damage)
    if issue == "duplicate":
        with ZipFile(path, "a") as archive, pytest.warns(UserWarning, match="Duplicate"):
            archive.writestr("manifest.json", b"{}")
    with pytest.raises(ValueError):
        read_archive(path)


def test_verifies_model_digest_and_binds_import_to_preview(tmp_path: Path):
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"original")
    path = tmp_path / "transfer.zip"
    write_archive(path, [_model(model)], print)
    selected = read_archive(path)

    def tamper(manifest, entries):
        entries[next(iter(entries))] = b"changed!"

    _rewrite(path, tamper)
    stage = tmp_path / "stage"
    stage.mkdir()
    with pytest.raises(ValueError, match="checksum"):
        stage_archive(path, selected, stage, print)
    assert "path" not in selected[0]

    replacement = tmp_path / "swap.zip"
    model.write_bytes(b"replaced")
    write_archive(replacement, [_model(model)], print)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        stage_archive(replacement, selected, empty, print)
    assert not list(empty.iterdir())


def test_bad_invocation_inputs_do_not_reach_import_planning(tmp_path: Path):
    item = _workflow()
    item["workflow"]["nodes"] = [
        {"type": "invocation", "id": "node", "data": {"type": "call_saved_workflow", "inputs": {"workflow_id": 22}}}
    ]
    with pytest.raises(ValueError):
        write_archive(tmp_path / "output.zip", [item], print)


def test_rejects_ambiguous_directory_paths_on_any_platform(tmp_path: Path):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "a.gguf").write_bytes(b"w")
    path = tmp_path / "transfer.zip"
    write_archive(path, [_model(folder)], print)

    def duplicate(manifest, entries):
        files = manifest["items"][0]["files"]
        files["model/A.gguf"] = files["model/a.gguf"]
        entries[next(iter(entries)).replace("a.gguf", "A.gguf")] = b"w"

    _rewrite(path, duplicate)
    with pytest.raises(ValueError, match="Conflicting"):
        read_archive(path)


def test_rejects_oversized_manifest_before_json_decoding(tmp_path: Path):
    path = tmp_path / "large.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", b" " * (5 << 20))
    with pytest.raises(ValueError, match="4 MiB"):
        read_archive(path)


@pytest.mark.parametrize(
    ("declared", "error"),
    [
        ("shards/model-00001.safetensors", None),
        ("shards/missing.safetensors", "selected model"),
        ("../../external.safetensors", "relative path inside the model folder"),
    ],
    ids=["nested-shard", "missing-shard", "escaping-shard"],
)
def test_staging_checks_shard_indexes_against_verified_files(tmp_path: Path, declared: str, error: str | None):
    folder = tmp_path / "model"
    folder.mkdir()
    shard_folder = folder / "shards"
    shard_folder.mkdir()
    shard = shard_folder / "model-00001.safetensors"
    shard.write_bytes(b"w")
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"tensor": declared}}))
    path = tmp_path / "transfer.zip"
    write_archive(path, [_model(folder)], print)
    stage = tmp_path / "stage"
    stage.mkdir()
    selected = read_archive(path)
    if error:
        with pytest.raises(ValueError, match=error):
            stage_archive(path, selected, stage, print)
        assert "path" not in selected[0]
    else:
        stage_archive(path, selected, stage, print)
        assert (selected[0]["path"] / "shards" / shard.name).read_bytes() == b"w"


def test_export_refuses_writing_the_zip_into_the_selected_model(tmp_path: Path):
    model = tmp_path / "folder"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"source")
    path = model / "transfer.zip"
    with pytest.raises(ValueError):
        write_archive(path, [_model(model)], print)
    assert not path.exists()
    assert (model / "model.safetensors").read_bytes() == b"source"
