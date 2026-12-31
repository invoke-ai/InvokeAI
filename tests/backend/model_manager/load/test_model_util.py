import errno
import os
from pathlib import Path

import pytest

from invokeai.backend.model_manager.load.model_util import calc_model_size_by_fs, calc_tokenizer_size_by_fs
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
