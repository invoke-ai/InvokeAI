import builtins
import errno
import json
import os
from pathlib import Path

import pytest

from invokeai.backend.model_manager.load.model_util import (
    _MAX_INDEX_JSON_BYTES,
    calc_model_size_by_fs,
    calc_tokenizer_size_by_fs,
)
from invokeai.backend.model_manager.taxonomy import ModelRepoVariant


def test_tokenizer_size_counts_known_files_only(tmp_path: Path) -> None:
    files = {
        "vocab.txt": 1,
        "spiece.model": 2,
        "tokenizer.json": 4,
        "tokenizer.json.gz": 8,
        "preprocessor_config.json": 16,
        "tokenizer.1.json": 64,
        "model.safetensors": 128,
        # Transformers searches for the versioned name, so it reads this one too.
        "my_tokenizer.4.0.0.json": 512,
        "tiktoken.model": 1024,
    }
    for name, size in files.items():
        (tmp_path / name).write_bytes(b"\0" * size)

    assert calc_tokenizer_size_by_fs(tmp_path) == 1631
    templates = tmp_path / "additional_chat_templates"
    templates.mkdir()
    (templates / "x.jinja").write_bytes(b"\0" * 32)
    (templates / "x.txt").write_bytes(b"\0" * 256)
    assert calc_tokenizer_size_by_fs(tmp_path) == 1663


def _link_folder(link: Path, target: Path) -> None:
    """A directory junction on Windows, which needs no privilege there, else a symlink."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_tokenizer_size_can_count_vocabularies_at_any_depth_and_spelling(tmp_path: Path) -> None:
    folder = tmp_path / "tokenizer"
    files = {
        "a/b/tokenizer.4.0.0.json": 1,
        "a/TOKENIZER.JSON": 2,
        "a/Vocab.json": 4,
        # Only vocabularies count below the folder itself.
        "a/config.json": 8,
        "a/model.safetensors": 16,
        "../outside/tokenizer.json": 32,
    }
    for name, size in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"\0" * size)
    _link_folder(folder / "linked", tmp_path / "outside")

    assert calc_tokenizer_size_by_fs(folder, search_subfolders=True) == 7
    assert calc_tokenizer_size_by_fs(folder) == 0


@pytest.mark.parametrize("operation", ["iterdir", "stat"])
@pytest.mark.parametrize("code", [errno.ENOMEM, errno.ENOENT], ids=["enomem", "missing"])
def test_tokenizer_sizing_distinguishes_allocation_failure_from_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, code: int
) -> None:
    vocab = tmp_path / "tokenizer.json"
    vocab.write_text("{}", encoding="utf-8")
    error = OSError(code, "file probe failed")
    real_operation = getattr(Path, operation)
    target = tmp_path if operation == "iterdir" else vocab

    def probe(path, *args, **kwargs):
        if path == target:
            raise error
        return real_operation(path, *args, **kwargs)

    monkeypatch.setattr(Path, operation, probe)
    if code == errno.ENOMEM:
        with pytest.raises(MemoryError, match="file probe failed") as caught:
            calc_tokenizer_size_by_fs(tmp_path)
        assert caught.value.__cause__ is error
    else:
        assert calc_tokenizer_size_by_fs(tmp_path) == 0


@pytest.mark.parametrize(
    "index_payload",
    [
        '{"metadata": {"total_size": 1}, "weight_map": {}}',
        '{"metadata": {"total_size": 0}, "weight_map": {}}',
        '{"metadata": {"total_size": -5}, "weight_map": {}}',
        '{"metadata": {"total_size": 1000000000000000}, "weight_map": {}}',
        "[" * 200_000,
    ],
    ids=["tiny", "zero", "negative", "huge", "deeply-nested"],
)
@pytest.mark.parametrize("variant", [None, "", "fp16"])
def test_calc_model_size_by_fs_ignores_total_size_and_falls_back_on_invalid_index(
    tmp_path: Path,
    index_payload: str,
    variant: str | None,
) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    if variant == "fp16":
        (tmp_path / "model.fp16-00001-of-00002.safetensors").write_bytes(b"\0" * 3000)
        (tmp_path / "model.fp16-00002-of-00002.safetensors").write_bytes(b"\0" * 5000)
        index_file = tmp_path / "model.safetensors.index.fp16.json"
    else:
        (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"\0" * 3000)
        (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"\0" * 5000)
        index_file = tmp_path / "model.safetensors.index.json"
    index_file.write_text(index_payload, encoding="utf-8")

    assert calc_model_size_by_fs(tmp_path, variant=variant) == 8000


@pytest.mark.parametrize("variant", [None, "", "fp16"])
def test_calc_model_size_by_fs_uses_index_weight_map_to_avoid_double_counting_duplicate_weights(
    tmp_path: Path,
    variant: str | None,
) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    if variant == "fp16":
        shard_1 = "model.fp16-00001-of-00002.safetensors"
        shard_2 = "model.fp16-00002-of-00002.safetensors"
        duplicate = "model.fp16.safetensors"
        index_file = tmp_path / "model.safetensors.index.fp16.json"
    else:
        shard_1 = "model-00001-of-00002.safetensors"
        shard_2 = "model-00002-of-00002.safetensors"
        duplicate = "model.safetensors"
        index_file = tmp_path / "model.safetensors.index.json"

    (tmp_path / shard_1).write_bytes(b"\0" * 3000)
    (tmp_path / shard_2).write_bytes(b"\0" * 5000)
    # Second full copy of the weights in the same directory (e.g. gemma-2-2b-it / CLIP-ViT-bigG layout).
    (tmp_path / duplicate).write_bytes(b"\0" * 8000)
    index_file.write_text(
        json.dumps(
            {
                # Tampered total_size must be ignored in favor of on-disk sizes of indexed shards.
                "metadata": {"total_size": 1},
                "weight_map": {
                    "layer.0.weight": shard_1,
                    "layer.1.weight": shard_1,
                    "layer.2.weight": shard_2,
                },
            }
        ),
        encoding="utf-8",
    )

    assert calc_model_size_by_fs(tmp_path, variant=variant) == 8000


def test_calc_model_size_by_fs_skips_opening_oversized_index_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"\0" * 3000)
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"\0" * 5000)
    index_file = tmp_path / "model.safetensors.index.json"
    index_file.write_bytes(b" " * (_MAX_INDEX_JSON_BYTES + 1))

    real_open = builtins.open
    opened_files: list[Path] = []

    def record_open(file, *args, **kwargs):
        opened_files.append(Path(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", record_open)

    assert calc_model_size_by_fs(tmp_path) == 8000
    assert index_file not in opened_files


@pytest.mark.parametrize("bad_target", ["../outside.safetensors", "missing-shard.safetensors"])
def test_calc_model_size_by_fs_falls_back_when_weight_map_references_invalid_file(
    tmp_path: Path,
    bad_target: str,
) -> None:
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"\0" * 3000)
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"\0" * 5000)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": {"w": bad_target}}),
        encoding="utf-8",
    )

    assert calc_model_size_by_fs(tmp_path) == 8000


def test_calc_model_size_by_fs_propagates_memory_error_during_index_parse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"\0" * 3000)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 3000}, "weight_map": {"w": "model-00001-of-00002.safetensors"}}),
        encoding="utf-8",
    )

    def raise_oom(*args, **kwargs):
        raise MemoryError("simulated json.loads OOM")

    monkeypatch.setattr(json, "loads", raise_oom)

    with pytest.raises(MemoryError, match="simulated json.loads OOM"):
        calc_model_size_by_fs(tmp_path)


@pytest.mark.parametrize("operation", ["iterdir", "stat"])
def test_calc_model_size_by_fs_reraises_enomem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str) -> None:
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(b"\0" * 64)
    error = OSError(errno.ENOMEM, "file probe failed")
    real_operation = getattr(Path, operation)
    target = tmp_path if operation == "iterdir" else shard

    def probe(path, *args, **kwargs):
        if path == target:
            raise error
        return real_operation(path, *args, **kwargs)

    monkeypatch.setattr(Path, operation, probe)
    with pytest.raises(MemoryError, match="file probe failed") as caught:
        calc_model_size_by_fs(tmp_path)
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("variant", [ModelRepoVariant.OpenVINO, ModelRepoVariant.Flax])
def test_model_size_for_variant_without_own_files_counts_untagged_weights(
    tmp_path: Path, variant: ModelRepoVariant
) -> None:
    unet = tmp_path / "unet"
    unet.mkdir()
    (unet / "config.json").write_text("{}", encoding="utf-8")
    (unet / "diffusion_pytorch_model.safetensors").write_bytes(b"\0" * 100)
    (unet / "openvino_model.bin").write_bytes(b"\0" * 64)
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf-8")

    assert calc_model_size_by_fs(tmp_path, subfolder="unet", variant=variant) == 100
    assert calc_model_size_by_fs(tmp_path, subfolder="scheduler", variant=variant) == 0
