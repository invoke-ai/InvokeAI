"""BiRefNet (Bilateral Reference Network) background removal.

`modeling_birefnet.py` is adapted from the model code published with the released checkpoints on Hugging Face
(https://huggingface.co/ZhengPeng7/BiRefNet, file `birefnet.py`) and from the GitHub repository it is generated from
(https://github.com/ZhengPeng7/BiRefNet), MIT (see `NOTICE.md`). Revisions:

- ZhengPeng7/BiRefNet (General): `birefnet.py`, 91,896 bytes, sha1 fd9ea5a2e853e873b2df9933c980a298344be608.
- ZhengPeng7/BiRefNet_HR, BiRefNet-matting, BiRefNet_lite: `birefnet.py`, 92,134 bytes. The three differ in one line
  (the Lite one selects the Swin-T backbone), the General revision from them in two comment lines only.
- GitHub ZhengPeng7/BiRefNet at 847fd9c325820b8b1649306d9f5afe0daf937f39: `models/birefnet.py`, `models/backbones/swin_v1.py`,
  `models/modules/*.py`. Checked against the Hugging Face file; the network the released weights describe is the same.

The local changes, and the only ones (each marked with an `# InvokeAI:` comment in the file):

- Not vendored: the Hugging Face `PreTrainedModel` wrapper and `PretrainedConfig` (replaced by a plain `nn.Module`
  that takes the backbone as an argument), the global `Config` and its training settings, the other backbones (VGG,
  ResNet, PVTv2, DINO), the refiner and stem layers, the non-deformable `ASPP`, `ResBlk`, `kornia`'s Laplacian, the
  auxiliary classifier and every training branch (multi-scale supervision outputs, gradient labels). The network of
  the released checkpoints is written in place of what `Config` selected: multi-scale input concatenation, three
  context skip connections, one `BasicDecBlk` squeeze block, the input-patch decoder branch, gradient attention,
  deformable ASPP, batch normalization. All of their parameters are still built, so the state dicts load strictly.
- `timm.layers.DropPath` and `to_2tuple` are replaced by local equivalents (timm is not a dependency), and timm's
  `trunc_normal_` by torch's. The `config.SDPA_enabled` branch of `WindowAttention` is removed.
- The `swin_v1_t/s/b/l` constructors are replaced by `BackboneSpec` in `checkpoint.py`.
- `DeformableConv2d.forward` moves the convolution's weight and bias to the input's device and dtype before the
  functional `deform_conv2d` call, which the model cache's partial-loading wrapper does not cover.
- `patches2image`, unused at inference, is removed.

Keep the file otherwise as upstream wrote it: it is excluded from `ruff format` (`pyproject.toml`).

The remaining modules are InvokeAI code: `checkpoint.py` reads a checkpoint's names and shapes and builds the module,
`preprocess.py` is the reference image transform, `working_memory.py` the estimator.
"""
