"""Turn uploaded bytes into a BGR image, whatever the format.

OpenCV reads PNG, JPEG, BMP, TIFF, WEBP and GIF. Pillow covers what it can't: AVIF, and HEIC/HEIF
(the iPhone's default photo format, via pillow-heif when installed). Phone photos are turned upright
from their EXIF orientation, transparency is flattened onto white, and 16-bit images become 8-bit.
"""
from __future__ import annotations

import io
import logging

import cv2
import numpy as np

log = logging.getLogger("imageio")
MIN_SIDE = 32          # smaller than this there is nothing to inspect
FORMATS = "PNG, JPG, BMP, TIFF, WEBP, GIF, AVIF or HEIC"

try:  # optional: iPhone HEIC/HEIF photos
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pillow_heif = None


class ImageReadError(ValueError):
    pass


def _with_pillow(data: bytes) -> np.ndarray | None:
    try:
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P", "PA"):
                im = im.convert("RGBA")
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im)
            rgb = np.asarray(im.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as exc:  # unreadable / unsupported / decompression bomb
        log.info("Pillow could not read the upload: %s", exc)
        return None


def read_image(data: bytes, max_side: int | None = None) -> np.ndarray:
    """Bytes -> HxWx3 uint8 BGR. Raises ImageReadError with a message meant for the user."""
    if not data:
        raise ImageReadError("The file is empty.")
    img = None
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        img = _with_pillow(data)
    if img is None:
        raise ImageReadError(f"The file is not a readable image (use {FORMATS}).")
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise ImageReadError(f"The image is only {w}x{h} pixels - too small to inspect "
                             f"(at least {MIN_SIDE}x{MIN_SIDE}). Upload the original photo.")
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)
