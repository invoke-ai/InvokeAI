"""Portable ZIP64 bundles. Read only declared, stored members, never extract a ZIP path directly."""

import hashlib
import io
import json
import os
import re
import shutil
import stat
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import BinaryIO
from zipfile import ZIP_STORED, ZipFile

if __package__:
    from invokeai.app.util.transfer.shard_index import validate_shard_index_weight_map
else:
    from shard_index import validate_shard_index_weight_map

_FORMAT = "invoke-transfer/1"
_MAX_MEMBERS = 10000
_MAX_METADATA = 4 << 20
MAX_WORKFLOW_BYTES = 32 << 20
WORKFLOW_LIMIT = f"{MAX_WORKFLOW_BYTES >> 20} MiB"
WEIGHT_SUFFIXES = (".safetensors", ".gguf")
WORKFLOW_FIELDS = ("kind", "name", "origin", "source_id")
MODEL_IDENTIFIER_FIELDS = ("name", "key", "hash", "base", "type")
_MODEL_FIELDS = ("kind", *MODEL_IDENTIFIER_FIELDS)
_SIDECARS = {
    "model_index.json",
    "modular_model_index.json",
    "config.json",
    "adapter_config.json",
    "quantization_config.json",
    "image_encoder.txt",
    "feature_extractor_config.json",
    "generation_config.json",
    "scheduler_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer.json.gz",
    "tekken.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
    "chat_template.jinja",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "spiece.model",
    "tokenizer.model",
    "sentencepiece.bpe.model",
}


class _ZipReader(io.BufferedReader):
    # ZipFile reads the entire central directory before the caller can check its member count.
    def read(self, size: int = -1) -> bytes:
        if size > _MAX_METADATA:
            raise ValueError("ZIP metadata exceeds the 4 MiB limit")
        return super().read(size)


def _copy(source: BinaryIO, target: BinaryIO) -> str:
    digest = hashlib.sha256()
    while chunk := source.read(1024 * 1024):
        digest.update(chunk)
        target.write(chunk)
    return digest.hexdigest()


def _is_safe_name(name: str) -> bool:
    return not (
        not name
        or len(name.encode()) > 255
        or not name.isprintable()
        or name.startswith(".")
        or name.endswith((" ", "."))
        or any(c in name for c in '<>:"/\\|?*')
        or re.fullmatch(
            r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|CLOCK\$|CONFIG\$|KEYBD\$|SCREEN\$|(?:COM|LPT)[0-9¹²³]",
            name.split(".", 1)[0].rstrip().upper(),
        )
    )


def _safe_name(name: str) -> None:
    if not _is_safe_name(name):
        raise ValueError(f"Unsafe model filename {name!r}")


def _supported(name: str) -> bool:
    return (
        name.endswith((*WEIGHT_SUFFIXES, ".safetensors.index.json"))
        or name in _SIDECARS
        or re.fullmatch(r"tokenizer\.[0-9]+(?:\.[0-9]+){0,2}\.json", name) is not None
    )


def _model_files(path: Path, depth: int = 0) -> Iterator[Path]:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Cannot export linked model path {path}")
    if depth > 16:
        raise ValueError("Model directory nesting exceeds 16 levels")
    if stat.S_ISDIR(info.st_mode):
        _safe_name(path.name)
        for child in path.iterdir():
            if not child.name.startswith("."):
                yield from _model_files(child, depth + 1)
    elif not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Cannot export special file {path}")
    elif _supported(path.name):
        _safe_name(path.name)
        yield path
    elif not depth or path.suffix.lower() in {".pt", ".bin", ".pth", ".ckpt", ".pkl", ".pickle", ".py"}:
        raise ValueError(f"Unsupported model file {path.name!r}. Only safetensors and GGUF weights can be exported.")


def encode_json(data: dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _check_output_path(path: Path, root: Path) -> None:
    if path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose a ZIP path outside the model being exported")


def check_workflow_bytes(total: int) -> None:
    if total > MAX_WORKFLOW_BYTES:
        raise ValueError(f"Workflows exceed the {WORKFLOW_LIMIT} transfer limit")


def write_archive(path: Path, items: list[dict], report: Callable[[str], None]) -> None:
    """Create a new archive exclusively. Never send the source model records or paths to the archive."""
    output = open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))
    created = os.fstat(output.fileno())
    try:
        with output, ZipFile(output, "w") as archive:
            records = []
            workflow_bytes = 0
            for index, item in enumerate(items):
                report(f"Exporting {item['name']}")
                if item["kind"] == "workflow":
                    body = encode_json(item["workflow"])
                    workflow_bytes += len(body)
                    check_workflow_bytes(workflow_bytes)
                    record = {key: item[key] for key in WORKFLOW_FIELDS}
                    record["sha256"] = hashlib.sha256(body).hexdigest()
                    archive.writestr(f"workflows/{index}.json", body)
                else:
                    record = {key: item[key] for key in _MODEL_FIELDS}
                    files = {}
                    root = item["path"]
                    _check_output_path(path, root)
                    for source in _model_files(root):
                        if len(archive.filelist) >= _MAX_MEMBERS - 1:
                            raise ValueError("Too many files to transfer in one ZIP")
                        relative = source.relative_to(root.parent).as_posix()
                        with (
                            source.open("rb") as stream,
                            archive.open(f"models/{index}/{relative}", "w", force_zip64=True) as member,
                        ):
                            before = os.fstat(stream.fileno())
                            if not stat.S_ISREG(before.st_mode) or not os.path.samestat(before, source.lstat()):
                                raise ValueError("The model source changed during export")
                            files[relative] = _copy(stream, member)
                            if (before.st_size, before.st_mtime_ns) != (stream.tell(), source.stat().st_mtime_ns):
                                raise ValueError(f"Model changed while exporting {source.name}")
                    record["files"] = files
                records.append(record)
            archive.writestr("manifest.json", encode_json({"format": _FORMAT, "items": records}))
        read_archive(path)  # Apply the same portability and metadata limits on both ends.
    except BaseException:
        if path.exists() and os.path.samestat(created, path.lstat()):
            path.unlink()
        raise


def preflight_export(path: Path, items: list[dict], report: Callable[[str], None]) -> list[dict]:
    """Remove export items that cannot be represented safely before asking for confirmation."""
    valid = []
    for item in items:
        if item["kind"] == "model":
            _check_output_path(path, item["path"])
        try:
            if item["kind"] == "workflow":
                _workflow(item["workflow"], item["name"])
            else:
                root = item["path"]
                _model_paths(file.relative_to(root.parent).as_posix() for file in _model_files(root))
            valid.append(item)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, UnicodeError, OverflowError) as error:
            report(f"Cannot export {item.get('name', 'item')} ({error}).")
    return valid


def _object(pairs: list) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON keys in transfer")
    return data


def _workflow(body: dict, name: str) -> None:
    strings = {"author", "contact", "description", "name", "notes", "tags", "version"}
    if (
        set(body) - strings - {"exposedFields", "nodes", "edges", "form", "meta"}
        or any(not isinstance(body[field], str) for field in strings)
        or body["name"] != name
        or set(body["meta"]) != {"category", "version"}
        or body["meta"]["category"] != "user"
        or not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", body["meta"]["version"])
        or (body.get("form") is not None and not isinstance(body["form"], dict))
        or any(not isinstance(body[k], list) for k in ("nodes", "edges", "exposedFields"))
        or any(
            set(field) != {"nodeId", "fieldName"} or not all(isinstance(value, str) for value in field.values())
            for field in body["exposedFields"]
        )
    ):
        raise ValueError("Invalid or bundled workflow")
    ids = set()
    returns = 0
    for node in body["nodes"]:
        if (
            not isinstance(node["id"], str)
            or not node["id"]
            or node["id"] in ids
            or node["type"] not in {"invocation", "notes", "current_image", "connector"}
            or not isinstance(node["data"], dict)
        ):
            raise ValueError("Invalid workflow node")
        ids.add(node["id"])
        if node["type"] == "invocation":
            data = node["data"]
            inputs = data.get("inputs", {})
            if (
                not isinstance(data["type"], str)
                or not isinstance(inputs, dict)
                or not all(isinstance(field, dict) for field in inputs.values())
            ):
                raise ValueError("Invalid invocation")
            if data["type"] == "call_saved_workflow":
                selected = inputs.get("workflow_id", {}).get("value")
                if selected is not None and not isinstance(selected, str):
                    raise ValueError("Malformed saved workflow reference")
            returns += data["type"] == "workflow_return"
    if returns > 1:
        raise ValueError("Multiple workflow returns")
    for edge in body["edges"]:
        if edge["source"] not in ids or edge["target"] not in ids:
            raise ValueError("Broken workflow connection")


def _model_paths(files: Iterable[str]) -> str:
    roots = set()
    paths = {}
    weight_count = 0
    for count, relative in enumerate(files, 1):
        if count >= _MAX_MEMBERS:
            raise ValueError("Too many files to transfer in one ZIP")
        parts = relative.split("/")
        if len(parts) > 17 or not _supported(parts[-1]):
            raise ValueError("Invalid model payload")
        weight_count += parts[-1].endswith(WEIGHT_SUFFIXES)
        roots.add(parts[0])
        for index, part in enumerate(parts, 1):
            _safe_name(part)
            prefix = "/".join(parts[:index])
            key = unicodedata.normalize("NFC", prefix).casefold()
            entry = (prefix, index == len(parts))
            if paths.setdefault(key, entry) != entry:
                raise ValueError("Conflicting model paths")
    if not weight_count:
        raise ValueError("No safetensors or GGUF weights in model")
    if len(roots) != 1:
        raise ValueError("A model must have a single file or directory root")
    return roots.pop()


def _model_root(files: dict) -> str:
    if not isinstance(files, dict):
        raise ValueError("No safetensors or GGUF weights in model")
    root = _model_paths(files)
    for digest in files.values():
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid model payload")
    return root


def _check_index(path: Path, files: dict, relative: str) -> None:
    # Some loaders resolve shard names from the index relative to its own directory.
    if path.stat().st_size > _MAX_METADATA:
        raise ValueError("Model index exceeds the 4 MiB limit")
    index = json.loads(path.read_bytes(), object_pairs_hook=_object)
    if path.name.endswith(".safetensors.index.json"):
        weights = validate_shard_index_weight_map(path, index, _is_safe_name)
        folder = relative.removesuffix(path.name)
        for name in weights.values():
            if not name.endswith(".safetensors") or folder + name not in files:
                raise ValueError("Shard index must refer to weights in the selected model")
    else:
        if not isinstance(index, dict):
            raise ValueError("Invalid model index")
        for name in index:
            _safe_name(name)


def _key(item: dict) -> tuple[str, str]:
    return item["kind"], item["source_id"] if item["kind"] == "workflow" else item["key"]


def _read(archive: ZipFile) -> list[dict]:
    members = archive.infolist()
    if len(members) > _MAX_MEMBERS or len(members) != len(set(archive.namelist())):
        raise ValueError("Too many or duplicate ZIP members")
    for member in members:
        if (
            member.orig_filename != member.filename
            or member.flag_bits & ~0x800
            or member.compress_type != ZIP_STORED
            or member.compress_size != member.file_size
            or stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFREG)
            or member.external_attr & (stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT)
        ):
            raise ValueError("Only unencrypted, stored regular files are accepted")
    if archive.getinfo("manifest.json").file_size > _MAX_METADATA:
        raise ValueError("ZIP manifest exceeds the 4 MiB limit")
    manifest = json.loads(archive.read("manifest.json"), object_pairs_hook=_object)
    encode_json(manifest)  # Reject non-finite numbers and malformed Unicode before any writes.
    items = manifest["items"]
    if (
        manifest["format"] != _FORMAT
        or set(manifest) != {"format", "items"}
        or not isinstance(items, list)
        or not items
    ):
        raise ValueError("Unsupported or empty transfer manifest")
    expected = {"manifest.json"}
    workflow_bytes = 0
    for index, item in enumerate(items):
        if item["kind"] == "workflow":
            if (
                set(item) != {*WORKFLOW_FIELDS, "sha256"}
                or not isinstance(item["origin"], str)
                or not item["source_id"]
                or item["source_id"].startswith("default_")
            ):
                raise ValueError("Invalid workflow entry")
            member_name = f"workflows/{index}.json"
            expected.add(member_name)
            workflow_bytes += archive.getinfo(member_name).file_size
            check_workflow_bytes(workflow_bytes)
            body = io.BytesIO()
            with archive.open(member_name) as member:
                if _copy(member, body) != item["sha256"]:
                    raise ValueError("Workflow checksum mismatch")
            item["workflow"] = json.loads(body.getvalue(), object_pairs_hook=_object)
            _workflow(item["workflow"], item["name"])
            encode_json(item["workflow"])
        elif item["kind"] == "model":
            if set(item) != {*_MODEL_FIELDS, "files"} or not all(
                isinstance(item[k], str) and item[k] for k in _MODEL_FIELDS
            ):
                raise ValueError("Invalid model entry")
            _model_root(item["files"])
            names = {f"models/{index}/{name}" for name in item["files"]}
            expected.update(names)
            item["size"] = sum(archive.getinfo(name).file_size for name in names)
        else:
            raise ValueError("Invalid transfer item")
    if expected != set(archive.namelist()) or len({_key(item) for item in items}) != len(items):
        raise ValueError("Unexpected ZIP members or repeated transfer items")
    return items


def _preview(archive: ZipFile) -> list[dict]:
    try:
        return _read(archive)
    except (TypeError, KeyError, AttributeError, RecursionError, NotImplementedError) as error:
        raise ValueError("Malformed transfer archive") from error


def read_archive(path: Path) -> list[dict]:
    with _ZipReader(io.FileIO(path)) as stream, ZipFile(stream) as archive:
        return _preview(archive)


def stage_archive(path: Path, items: list[dict], directory: Path, report: Callable[[str], None]) -> None:
    """Verify the selected items in caller-owned private scratch space before submitting anything to Invoke."""
    if directory.is_symlink() or any(directory.iterdir()):
        raise ValueError("Staging needs an empty directory")
    directory = directory.resolve()
    with _ZipReader(io.FileIO(path)) as stream, ZipFile(stream) as archive:
        preview = {_key(item): (index, item) for index, item in enumerate(_preview(archive))}
        if (
            not items
            or len({_key(item) for item in items}) != len(items)
            or any(_key(item) not in preview or preview[_key(item)][1] != item for item in items)
        ):
            raise ValueError("Selection changed since preview. Reopen the archive.")
        if sum(item.get("size", 0) for item in items) > shutil.disk_usage(directory).free:
            raise ValueError("Insufficient disk space to stage selected models")
        staged = []
        for item in items:
            if item["kind"] != "model":
                continue
            report(f"Verifying {item['name']}")
            index = preview[_key(item)][0]
            root = directory / str(index)
            for relative, digest in item["files"].items():
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(f"models/{index}/{relative}") as member, target.open("xb") as output:
                    if _copy(member, output) != digest:
                        raise ValueError("Model checksum mismatch")
                if target.name.endswith(".safetensors.index.json") or target.name in {
                    "model_index.json",
                    "modular_model_index.json",
                }:
                    _check_index(target, item["files"], relative)
            staged.append((item, root / _model_root(item["files"])))
        for item, model in staged:
            item["path"] = model
