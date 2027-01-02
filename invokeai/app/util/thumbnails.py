import os

import numpy as np
from PIL import Image

# 16-bit images up to this value may be 12-bit masks or label maps, also after a resize that overshoots: they are not scaled.
MAX_UNSCALED_GRAYSCALE = 8191


def get_thumbnail_name(image_name: str) -> str:
    """Formats given an image name, returns the appropriate thumbnail image name"""
    thumbnail_name = os.path.splitext(image_name)[0] + ".webp"
    return thumbnail_name


def make_thumbnail(image: Image.Image, size: int = 256) -> Image.Image:
    """Makes a thumbnail from a PIL Image"""
    # Pillow cannot resize some source modes (notably large ``I;16`` images). Convert to
    # a mode supported by the WEBP thumbnail writer while preserving transparency.
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    thumbnail = convert_image_mode(image, "RGBA" if has_alpha else "RGB")
    thumbnail.thumbnail(size=(size, size))
    return thumbnail


def convert_image_mode(image: Image.Image, mode: str) -> Image.Image:
    """Converts a copy of the image to the mode, scaling 16-bit grayscale to 8 bits instead of clipping it"""
    if image.mode.startswith("I;16") and mode in ("L", "RGB", "RGBA", "CMYK", "YCbCr", "LAB", "HSV"):
        if "transparency" not in image.info and (pixels := np.asarray(image)).max(initial=0) > MAX_UNSCALED_GRAYSCALE:
            gray = Image.fromarray(np.rint(pixels / np.float32(257)).astype(np.uint8))
            gray.info = image.info.copy()
            return gray if mode == "L" else gray.convert(mode)
    return image.convert(mode)
