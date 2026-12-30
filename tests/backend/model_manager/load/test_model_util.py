import builtins
import errno
from pathlib import Path

import pytest

from invokeai.backend.model_manager.load.model_util import calc_model_size_by_fs, calc_tokenizer_size_by_fs


def test_tokenizer_size_counts_known_files_only(tmp_path: Path) -> None:
    files = {
        "vocab.txt": 1,
        "spiece.model": 2,
        "tokenizer.json": 4,
        "tokenizer.json.gz": 8,
        "preprocessor_config.json": 16,
        "tokenizer.1.json": 64,
        "model.safetensors": 128,
    }
    for name, size in files.items():
        (tmp_path / name).write_bytes(b"\0" * size)

    assert calc_tokenizer_size_by_fs(tmp_path) == 95
    templates = tmp_path / "additional_chat_templates"
    templates.mkdir()
    (templates / "x.jinja").write_bytes(b"\0" * 32)
    (templates / "x.txt").write_bytes(b"\0" * 256)
    assert calc_tokenizer_size_by_fs(tmp_path) == 127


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
def test_calc_model_size_by_fs_sums_shards_without_reading_index_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    index_payload: str,
    variant: str | None,
) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    if variant == "fp16":
        (tmp_path / "model.fp16-00001-of-00002.safetensors").write_bytes(b"\0" * 3000)
        (tmp_path / "model.fp16-00002-of-00002.safetensors").write_bytes(b"\0" * 5000)
        index_file = tmp_path / "model.fp16.safetensors.index.fp16.json"
    else:
        (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"\0" * 3000)
        (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"\0" * 5000)
        index_file = tmp_path / "model.safetensors.index.json"
    index_file.write_text(index_payload, encoding="utf-8")

    real_open = builtins.open
    opened_files: list[Path] = []

    def record_open(file, *args, **kwargs):
        opened_files.append(Path(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", record_open)

    assert calc_model_size_by_fs(tmp_path, variant=variant) == 8000
    assert index_file not in opened_files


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
