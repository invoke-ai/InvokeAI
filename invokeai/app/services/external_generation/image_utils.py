from __future__ import annotations

import base64
import io

from PIL import Image
from PIL.Image import Image as PILImageType


def encode_image_base64(image: PILImageType, format: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_image_base64(encoded: str) -> PILImageType:
    data = base64.b64decode(encoded)
    image = Image.open(io.BytesIO(data))
    # Keep transparency (e.g. a "transparent" background request) instead of flattening it away.
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        return image.convert("RGBA")
    return image.convert("RGB")


_MASK_THRESHOLD = 128


def mask_to_provider_format(mask: PILImageType, init_image: PILImageType, mask_format: str) -> PILImageType | None:
    """Convert a mask in Invoke's convention (black regenerates, white keeps) to the form a provider takes, at the
    size of the init image. Returns None when the mask regenerates nothing.

    - `alpha`: an RGBA copy of the init image whose alpha is 0 where the model regenerates and 255 where it keeps.
    - `binary`: white where the model regenerates, black where it keeps.
    - `none`: the mask as given.

    The mask is thresholded at 128, so feathered edges become hard edges: no provider takes a soft mask.
    """
    if mask_format == "none":
        return mask
    keep = mask.convert("L")
    if keep.size != init_image.size:
        keep = keep.resize(init_image.size, Image.Resampling.LANCZOS)
    keep = keep.point(lambda value: 255 if value >= _MASK_THRESHOLD else 0)
    if keep.getextrema()[0] != 0:
        return None
    if mask_format == "binary":
        return keep.point(lambda value: 255 - value)
    rgba = init_image.convert("RGBA")
    rgba.putalpha(keep)
    return rgba
