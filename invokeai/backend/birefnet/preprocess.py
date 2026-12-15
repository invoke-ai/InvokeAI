"""The image transform BiRefNet is run with, and how its matte is brought back to the image.

Reference (the model cards' and `handler.py`'s inference example of ZhengPeng7/BiRefNet and its siblings)::

    transforms.Compose([
        transforms.Resize((resolution, resolution)),   # a PIL image: Pillow's bilinear, antialiased, aspect not kept
        transforms.ToTensor(),                         # RGB, float32 in [0, 1]
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    pred = model(batch)[-1].sigmoid()                  # last output: the logits
    mask = ToPILImage()(pred[0].squeeze()).resize(image.size)   # 8 bit, Pillow's default bicubic

`preprocess_image` is that transform. `matte_from_probabilities` differs from the reference in one respect: the matte is
resized back as float32 (Pillow's bicubic on mode "F") instead of after rounding to 8 bit, so that the soft edge the
model predicts is not quantized twice. The sigmoid is taken in float32.
"""

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_image(image: Image.Image, resolution: int) -> torch.Tensor:
    """The model's input for `image`: a (1, 3, resolution, resolution) float32 tensor."""
    resized = image.convert("RGB").resize((resolution, resolution), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    array = (array - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)


def matte_from_probabilities(probabilities: torch.Tensor, width: int, height: int) -> np.ndarray:
    """The matte for an image of `width` x `height`: a (height, width) float32 array in [0, 1].

    `probabilities` is the sigmoid of the model's last output, (1, 1, resolution, resolution), a float32 tensor on the
    CPU. Take the sigmoid in float32 on the model's device, where the logits are, so only this tensor leaves the lock.
    """
    matte = probabilities.numpy().reshape(probabilities.shape[-2], probabilities.shape[-1])
    if matte.shape != (height, width):
        matte = np.asarray(
            Image.fromarray(np.ascontiguousarray(matte, dtype=np.float32)).resize(
                (width, height), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        )
    return np.clip(matte, 0.0, 1.0)


def apply_matte(source: Image.Image, matte: np.ndarray) -> tuple[Image.Image, Image.Image]:
    """The cut-out and its mask: `source` with its alpha multiplied by `matte` (the colors are untouched), and the
    new alpha channel as an "L" image.

    `source` must be RGBA and the size of `matte`. The alpha is `round(matte * source_alpha)`, so a source that is
    already partly transparent stays so, and the soft values of the matte survive: nothing is thresholded.
    """
    rgba = np.asarray(source.convert("RGBA"), dtype=np.uint8)
    if rgba.shape[:2] != matte.shape:
        raise ValueError(f"the matte is {matte.shape[::-1]} but the image is {rgba.shape[1::-1]}")
    # One float32 buffer, rounded and cast into the uint8 alpha, which is also the cut-out's alpha channel.
    cutout = rgba.copy()
    alpha = cutout[..., 3]
    product = np.multiply(matte, alpha, dtype=np.float32)
    np.rint(product, out=product)
    alpha[...] = product
    return Image.fromarray(cutout), Image.fromarray(np.ascontiguousarray(alpha))
