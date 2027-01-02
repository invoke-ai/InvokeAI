"""BiRefNet checkpoints for tests: the state dict of a supported or tiny backbone, as a stripped fixture (names, shapes
and dtypes only) or as a real, tiny safetensors file."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.birefnet import checkpoint
from invokeai.backend.birefnet.checkpoint import BACKBONES, BackboneSpec, build_birefnet
from tests.model_identification.stripped_model_on_disk import StrippedModelOnDisk

# A backbone small enough to run: widths 8..64, one block per stage, windows of 4. It is the real network in every
# other respect, decoder included.
TINY = BackboneSpec("swin_tiny_test", 8, (1, 1, 1, 1), (1, 1, 2, 2), 4)
# Swin-S: the same widths as Swin-T with 18 blocks in the third stage. A BiRefNet that is recognized and not supported.
SWIN_S = BackboneSpec("swin_v1_s", 96, (2, 2, 18, 2), (3, 6, 12, 24), 7)


@pytest.fixture
def tiny_backbone(monkeypatch: pytest.MonkeyPatch) -> BackboneSpec:
    """`TINY` as a supported backbone for the test."""
    monkeypatch.setitem(BACKBONES, TINY.name, TINY)
    return TINY


def meta_state_dict(spec: BackboneSpec, dtype: torch.dtype = torch.float16) -> dict[str, torch.Tensor]:
    """The state dict `spec`'s network has, on the meta device, its floating-point tensors in `dtype`."""
    state_dict = {}
    for name, (shape, is_float) in checkpoint.expected_tensors(spec).items():
        state_dict[name] = torch.empty(shape, dtype=dtype if is_float else torch.int64, device="meta")
    return state_dict


def write_stripped(path: Path, state_dict: dict[str, torch.Tensor]) -> Path:
    """A stripped `.safetensors` fixture of `state_dict`, readable through `StrippedModelOnDisk`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stripped = StrippedModelOnDisk.strip(state_dict)
    path.write_text(json.dumps({**stripped, StrippedModelOnDisk.METADATA_KEY: {"format": "pt"}}))
    return path


def write_real(
    path: Path, spec: BackboneSpec, dtype: torch.dtype = torch.float16, seed: int = 0
) -> dict[str, torch.Tensor]:
    """A real safetensors file of a randomly initialized `spec` network, returned as saved (float tensors in
    `dtype`)."""
    torch.manual_seed(seed)
    model = build_birefnet(spec)
    saved = {
        name: (tensor.to(dtype) if tensor.is_floating_point() else tensor).contiguous()
        for name, tensor in model.state_dict().items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(saved, path)
    return saved


def write_folder_config(folder: Path, architecture: str = "BiRefNet") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"architectures": [architecture], "bb_pretrained": False}))
