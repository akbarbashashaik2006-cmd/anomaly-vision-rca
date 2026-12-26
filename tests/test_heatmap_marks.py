"""The marks drawn on the heat map must agree with the verdict."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.vision.engine import marked_map  # noqa: E402


def _map(peak, at=(60, 140), size=(200, 300)):
    yy, xx = np.mgrid[:size[0], :size[1]]
    bump = np.exp(-((yy - at[0]) ** 2 + (xx - at[1]) ** 2) / (2 * 8.0 ** 2))
    return (0.15 + (peak - 0.15) * bump).astype(np.float32)


def test_defective_part_always_gets_its_defect_marked():
    """A part judged defective whose heat stays under the outline level used to show nothing at all
    (21% of defective held-out photos)."""
    m, regions = marked_map(_map(peak=0.35), flagged=True)
    assert regions, "a defective part must show where the defect is"
    x, y, w, h = regions[0]["bbox"]
    assert x <= 140 <= x + w and y <= 60 <= y + h  # the mark is on the hottest spot
    assert m.max() > 0.5 and abs(float(np.median(m)) - 0.15) < 1e-3  # spot lifted, background untouched


def test_part_that_passed_gets_no_defect_marks():
    """A part that passed used to get outlines and boxes whenever one spot was warm."""
    m, regions = marked_map(_map(peak=0.8), flagged=False)
    assert regions == [] and m.max() == np.float32(0.8)  # heat is shown as it is, nothing outlined


def test_strong_defect_is_left_as_it_was():
    raw = _map(peak=0.9)
    m, regions = marked_map(raw, flagged=True)
    assert np.array_equal(m, raw) and len(regions) == 1


def test_tiny_defect_still_gets_a_mark():
    m, regions = marked_map(_map(peak=0.9, size=(1000, 1000)) * 0 + 0.15 + (np.arange(10**6).reshape(1000, 1000) == 5050) * 0.8,
                            flagged=True)
    assert len(regions) == 1
    x, y, w, h = regions[0]["bbox"]
    assert w >= 30 and h >= 30 and x <= 50 <= x + w and y <= 5 <= y + h  # big enough to see, still on the spot


def test_saved_picture_shows_the_same_box_as_the_page(tmp_path, monkeypatch):
    """The overlay picture recomputed its own boxes and lost the box of a tiny defect the page did show."""
    import cv2
    from app.vision import engine
    from types import SimpleNamespace
    monkeypatch.setattr(engine, "settings", SimpleNamespace(media_dir=tmp_path))
    raw = np.full((512, 768), 0.15, np.float32)
    raw[120, 300] = 0.4  # one hot pixel: smaller than the normal region filter
    shown, regions = marked_map(raw, flagged=True)
    assert len(regions) == 1
    engine.save_visuals(np.full((512, 768, 3), 128, np.uint8), shown, "t", marks=True, regions=regions)
    ov = cv2.imread(str(tmp_path / "t_overlay.jpg"))
    x, y, w, h = regions[0]["bbox"]
    edge = ov[y, x:x + w].astype(int)  # top edge of the box: yellow (B low, G and R high)
    assert ((edge[:, 1] > 180) & (edge[:, 2] > 180) & (edge[:, 0] < 120)).mean() > 0.5
