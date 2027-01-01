import os
import struct

from PIL import ExifTags, Image


def get_thumbnail_name(image_name: str) -> str:
    """Formats given an image name, returns the appropriate thumbnail image name"""
    thumbnail_name = os.path.splitext(image_name)[0] + ".webp"
    return thumbnail_name


_EXIF_TRANSFORMS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def apply_exif_orientation(image: Image.Image) -> Image.Image:
    """Orient pixels without serializing unrelated, potentially malformed EXIF tags."""
    # PNG getexif() may load pixels. Let decode failures reach the caller.
    image.load()
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation)
    except (OSError, SyntaxError, TypeError, ValueError, struct.error):
        return image

    method = _EXIF_TRANSFORMS.get(orientation) if isinstance(orientation, int) else None
    if method is None:
        return image

    oriented = image.transpose(method)
    # Pillow can also read orientation from a raw PNG profile or XMP after a transpose.
    for key in ("exif", "Raw profile type exif", "xmp", "XML:com.adobe.xmp"):
        oriented.info.pop(key, None)
    return oriented


def make_thumbnail(image: Image.Image, size: int = 256) -> Image.Image:
    """Makes a thumbnail from a PIL Image"""
    # Pillow cannot resize some source modes (notably large ``I;16`` images). Convert to
    # a mode supported by the WEBP thumbnail writer while preserving transparency.
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    thumbnail = image.convert("RGBA" if has_alpha else "RGB")
    thumbnail.thumbnail(size=(size, size))
    return thumbnail
