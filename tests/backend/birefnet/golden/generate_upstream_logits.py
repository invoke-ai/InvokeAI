"""Generates `upstream_swin_t_logits.npy`, the golden file of `tests/backend/birefnet/test_upstream_parity.py`.

It runs UPSTREAM's BiRefNet (swin_v1_t, built by the `birefnet.py` and `BiRefNet_config.py` of the Hugging Face repo
ZhengPeng7/BiRefNet_lite) on the seeded weights and input of `tests/backend/birefnet/seeded_weights.py`, on the CPU in
float32, and saves the logits. The upstream files are plain Python: they are copied into a temporary package and
imported from there as they are. No `trust_remote_code`, no transformers model loading, and no InvokeAI import. Run it in
a throwaway environment that has upstream's dependencies, not in InvokeAI's::

    python -m venv <venv>
    <venv python> -m pip install torch torchvision timm kornia "transformers>=4.50,<5" einops numpy
    <venv python> tests/backend/birefnet/golden/generate_upstream_logits.py <upstream_dir> tests/backend/birefnet/golden/upstream_swin_t_logits.npy

`<upstream_dir>` (the first argument) is a Hugging Face snapshot of ZhengPeng7/BiRefNet_lite, whose `birefnet.py` selects swin_v1_t; its
weights are not read. It only needs regenerating if the seeded weights or the input change.

This file has no `test_` prefix, so pytest does not collect it.
"""

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

SEEDED_WEIGHTS = Path(__file__).resolve().parents[1] / "seeded_weights.py"


def _import_seeded_weights():
    spec = importlib.util.spec_from_file_location("seeded_weights", SEEDED_WEIGHTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(upstream_dir: str, out_file: str) -> None:
    seeded = _import_seeded_weights()
    source = Path(upstream_dir)
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "upstream_birefnet"
        package.mkdir()
        (package / "__init__.py").write_text("")
        # `birefnet.py` imports the config as `from .BiRefNet_config import BiRefNetConfig`: a package is all it needs.
        for name in ("birefnet.py", "BiRefNet_config.py"):
            shutil.copyfile(source / name, package / name)
        sys.path.insert(0, tmp)
        try:
            from upstream_birefnet.birefnet import BiRefNet
            from upstream_birefnet.BiRefNet_config import BiRefNetConfig

            torch.set_float32_matmul_precision("highest")
            model = BiRefNet(config=BiRefNetConfig(bb_pretrained=False))
        finally:
            sys.path.remove(tmp)

    state_dict = model.state_dict()
    window = state_dict["bb.layers.0.blocks.0.attn.relative_position_index"].shape
    assert tuple(window) == (49, 49), f"expected the swin_v1_t backbone (window 7), got an index of {tuple(window)}"
    state_dict.update(seeded.seeded_floats(state_dict))
    model.load_state_dict(state_dict, strict=True)
    model = model.float().eval().cpu()
    with torch.no_grad():
        outputs = model(seeded.seeded_input())
    logits = outputs[-1]
    assert logits.shape == (1, 1, *seeded.INPUT_SHAPE[2:]), logits.shape
    assert torch.isfinite(logits).all()
    np.save(out_file, logits.numpy().astype(np.float32))
    print(f"saved {out_file}: shape {tuple(logits.shape)}, mean {logits.mean():.6f}, std {logits.std():.6f}")
    print(f"torch {torch.__version__}, {len(state_dict)} tensors loaded strictly")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
