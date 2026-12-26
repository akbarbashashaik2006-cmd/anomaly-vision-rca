"""Any photo a user uploads should be read (or refused with a clear message, never a crash)."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.vision.imageio import ImageReadError, read_image  # noqa: E402

RGB = np.zeros((120, 160, 3), np.uint8)
RGB[:, :80] = (200, 30, 30)  # left half red, right half black: shows orientation and colour order


def _pil(fmt, img=None, **kw):
    b = io.BytesIO()
    (img or Image.fromarray(RGB)).save(b, fmt, **kw)
    return b.getvalue()


def test_avif_photo_is_read():
    """AVIF uploads were refused as 'not a readable image' (OpenCV can't decode them)."""
    img = read_image(_pil("AVIF"))
    assert img.shape == (120, 160, 3) and img[60, 20, 2] > 150  # BGR: red is channel 2


def test_iphone_heic_photo_is_read():
    pytest.importorskip("pillow_heif")
    img = read_image(_pil("HEIF"))
    assert img.shape == (120, 160, 3) and img[60, 20, 2] > 150


def test_phone_photo_is_turned_upright():
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways, "rotate 90 to view"
    sideways = Image.fromarray(RGB).transpose(Image.Transpose.ROTATE_270)
    img = read_image(_pil("JPEG", sideways, exif=exif))
    assert img.shape[:2] == (120, 160)


def test_transparent_and_16_bit_images_become_normal_colour():
    rgba = Image.fromarray(np.dstack([RGB, np.full(RGB.shape[:2], 255, np.uint8)]), "RGBA")
    assert read_image(_pil("PNG", rgba)).shape == (120, 160, 3)
    ok, buf = cv2.imencode(".png", RGB.astype(np.uint16) * 257)
    img = read_image(buf.tobytes())
    assert img.dtype == np.uint8 and img.shape == (120, 160, 3)


@pytest.mark.parametrize("data, words", [(b"", "empty"), (b"hello", "not a readable image")])
def test_bad_files_get_a_clear_message(data, words):
    """An empty upload crashed the server with a 500 error."""
    with pytest.raises(ImageReadError, match=words):
        read_image(data)


def test_tiny_images_are_refused():
    """A 1x1 or 12x12 image used to come back as 'pass', which means nothing."""
    with pytest.raises(ImageReadError, match="too small"):
        read_image(_pil("PNG", Image.new("RGB", (12, 12))))


def test_large_photos_are_shrunk():
    img = read_image(_pil("JPEG", Image.new("RGB", (4032, 3024))), max_side=2048)
    assert img.shape[:2] == (1536, 2048)


def test_empty_upload_is_a_clear_error_not_a_crash(monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    monkeypatch.setitem(main.STATE, "ready", True)
    r = TestClient(main.app).post("/api/analyze", files={"file": ("e.png", b"", "image/png")})
    assert r.status_code == 422 and "empty" in r.json()["detail"]
