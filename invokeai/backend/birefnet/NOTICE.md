# BiRefNet vendored inference code

`modeling_birefnet.py` in this package is adapted from the BiRefNet model code, licensed under the MIT License.

Sources:

- The model code published with the released checkpoints on Hugging Face, file `birefnet.py` (a single file that
  inlines the repository's modules), from the repositories
  - https://huggingface.co/ZhengPeng7/BiRefNet: 91,896 bytes, sha1 `fd9ea5a2e853e873b2df9933c980a298344be608`;
  - https://huggingface.co/ZhengPeng7/BiRefNet_HR, https://huggingface.co/ZhengPeng7/BiRefNet-matting and
    https://huggingface.co/ZhengPeng7/BiRefNet_lite: 92,134 bytes each, the HR and matting files identical (sha1
    `4d6650dcfe1234c5dac4c14815adc85b15779825`), the lite file differing in one line, the backbone selection
    (sha1 `086bfaea3614716ebee44d052f6b36d73d3e5d44`). The General file differs from them in two comment lines.
- The GitHub repository https://github.com/ZhengPeng7/BiRefNet at commit
  `847fd9c325820b8b1649306d9f5afe0daf937f39`: `models/birefnet.py`, `models/backbones/swin_v1.py`,
  `models/modules/aspp.py`, `models/modules/decoder_blocks.py`, `models/modules/deform_conv.py` and
  `models/modules/lateral_blocks.py`, which the Hugging Face file was compared against.

Copyright (c) 2024 ZhengPeng. Licensed under the MIT License; the repository's `LICENSE` file is the MIT License text
with that copyright line. The Swin Transformer backbone inside the file carries its own header, "Swin Transformer,
Copyright (c) 2021 Microsoft, Licensed under The MIT License, Written by Ze Liu, Yutong Lin, Yixuan Wei", which is kept.

Modifications by the InvokeAI project: the Hugging Face and training wrappers, the unused backbones and refiners and
all training branches were removed, the timm helpers (`DropPath`, `to_2tuple`) were replaced by local equivalents, the
deformable convolution moves its weights to the input's device and dtype, and `patches2image` was removed. Each change is
marked with an `# InvokeAI:` comment in the file, and the full list is in `__init__.py`.

The remaining modules in this package are original InvokeAI code that drives the vendored model in InvokeAI
invocations.

The BiRefNet model **weights** are released under the MIT License as well, as stated in the `license: mit` field of
each model card (ZhengPeng7/BiRefNet, BiRefNet_HR, BiRefNet-matting, BiRefNet_lite).
