"""Datasets: MVTec AD folder layout, plus a synthetic industrial set.

MVTec AD layout (per category):
    <root>/<category>/train/good/*.png
    <root>/<category>/test/<good|defect_type>/*.png
    <root>/<category>/ground_truth/<defect_type>/<name>_mask.png

`make_synthetic` writes the same layout, so every script runs unchanged on
either. The synthetic set exists for smoke tests and demos where MVTec AD
cannot be downloaded; it is not a benchmark.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import cv2
import numpy as np

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


@dataclass
class Sample:
    path: str
    label: int               # 0 good, 1 defective
    defect_type: str         # "good" or folder name
    mask_path: str | None


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: str | None, shape: tuple[int, int]) -> np.ndarray:
    if path is None or not os.path.exists(path):
        return np.zeros(shape, np.uint8)
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.uint8)


def _files(d: str) -> list[str]:
    return sorted(p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(IMG_EXT))


def categories(root: str) -> list[str]:
    return sorted(c for c in os.listdir(root)
                  if os.path.isdir(os.path.join(root, c, "train", "good")))


def train_samples(root: str, category: str) -> list[Sample]:
    return [Sample(p, 0, "good", None) for p in _files(os.path.join(root, category, "train", "good"))]


def test_samples(root: str, category: str) -> list[Sample]:
    out = []
    test_dir = os.path.join(root, category, "test")
    for dtype in sorted(os.listdir(test_dir)):
        for p in _files(os.path.join(test_dir, dtype)):
            mask = None
            if dtype != "good":
                stem = os.path.splitext(os.path.basename(p))[0]
                mask = os.path.join(root, category, "ground_truth", dtype, f"{stem}_mask.png")
            out.append(Sample(p, int(dtype != "good"), dtype, mask))
    return out


# --------------------------------------------------------------- synthetic
def _surface(kind: str, size: int, rng: np.random.Generator) -> np.ndarray:
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    light = 1.0 + 0.08 * np.sin(xx / w * np.pi * rng.uniform(0.5, 1.5) + rng.uniform(0, 6))
    if kind == "metal":
        # Brushed steel: horizontal streaks.
        streak = rng.normal(0, 1, (h, 1)).astype(np.float32)
        streak = np.repeat(streak, w, 1)
        noise = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.0)
        streak = cv2.GaussianBlur(streak + 0.3 * rng.normal(0, 1, (h, w)).astype(np.float32), (31, 1), 0)
        base = 150 + 10 * streak + 4 * noise
        img = np.stack([base, base + 3, base + 6], -1) * light[..., None]
    elif kind == "fabric":
        # Woven twill: two crossing sinusoids with jitter.
        period = rng.uniform(7, 9)
        jitter = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 6) * 2
        weave = np.sin((xx + yy + jitter) / period * 2 * np.pi) * np.sin((xx - yy) / period * np.pi)
        noise = rng.normal(0, 4, (h, w)).astype(np.float32)
        base = 110 + 25 * weave + noise
        img = np.stack([base * 0.55, base * 0.75, base * 1.0], -1) * light[..., None]
    else:
        raise ValueError(kind)
    return np.clip(img, 0, 255)


def _defect(img: np.ndarray, dtype: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cx, cy = rng.integers(w // 5, 4 * w // 5), rng.integers(h // 5, 4 * h // 5)
    out = img.copy()
    if dtype == "scratch":
        # Long thin bright line, slightly curved.
        length = rng.uniform(0.25, 0.5) * w
        ang = rng.uniform(0, np.pi)
        t = np.linspace(-0.5, 0.5, 40)
        bend = rng.uniform(-0.15, 0.15) * length
        pts = np.stack([cx + t * length * np.cos(ang) - bend * (t ** 2) * np.sin(ang),
                        cy + t * length * np.sin(ang) + bend * (t ** 2) * np.cos(ang)], -1)
        cv2.polylines(mask, [pts.astype(np.int32)], False, 1, int(rng.integers(2, 4)))
        delta = rng.choice([1, -1]) * rng.uniform(18, 35)
        out = out + delta * cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)[..., None]
    elif dtype == "crack":
        # Dark branching polyline.
        def branch(x, y, ang, n, width):
            for _ in range(n):
                nx = x + np.cos(ang) * rng.uniform(4, 9)
                ny = y + np.sin(ang) * rng.uniform(4, 9)
                cv2.line(mask, (int(x), int(y)), (int(nx), int(ny)), 1, width)
                if rng.random() < 0.08 and n > 4:
                    branch(nx, ny, ang + rng.choice([-1, 1]) * rng.uniform(0.5, 1.0), n // 2, 1)
                x, y, ang = nx, ny, ang + rng.normal(0, 0.35)
        branch(cx, cy, rng.uniform(0, 2 * np.pi), int(rng.integers(8, 14)), 2)
        out = out * (1 - rng.uniform(0.3, 0.5) * cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0))[..., None]
    elif dtype == "contamination":
        # Soft brownish blob (oil, rust).
        r = rng.uniform(0.05, 0.1) * w
        blob = np.zeros((h, w), np.float32)
        for _ in range(4):
            cv2.circle(blob, (int(cx + rng.normal(0, r / 2)), int(cy + rng.normal(0, r / 2))),
                       int(r * rng.uniform(0.6, 1.0)), 1.0, -1)
        blob = cv2.GaussianBlur(blob, (0, 0), r / 3)
        mask = (blob > 0.3).astype(np.uint8)
        tint = np.array([120, 80, 40], np.float32)  # RGB rust/oil
        a = rng.uniform(0.2, 0.35) * blob[..., None]
        out = out * (1 - a) + tint * a
    elif dtype == "hole":
        # Dark round pit with a bright rim.
        r = int(rng.uniform(0.02, 0.045) * w)
        cv2.circle(mask, (int(cx), int(cy)), r + 2, 1, -1)
        rim = np.zeros((h, w), np.float32)
        cv2.circle(rim, (int(cx), int(cy)), r + 1, 1.0, 2)
        pit = np.zeros((h, w), np.float32)
        cv2.circle(pit, (int(cx), int(cy)), r, 1.0, -1)
        pit = cv2.GaussianBlur(pit, (3, 3), 0)
        out = out * (1 - 0.5 * pit)[..., None] + 30 * cv2.GaussianBlur(rim, (3, 3), 0)[..., None]
    else:
        raise ValueError(dtype)
    return np.clip(out, 0, 255), mask


SYNTH_DEFECTS = ("scratch", "crack", "contamination", "hole")


def make_synthetic(root: str, kinds=("metal", "fabric"), size: int = 256, n_train: int = 120,
                   n_test_good: int = 40, n_test_per_defect: int = 25, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for kind in kinds:
        base = os.path.join(root, f"synthetic_{kind}")
        def save(sub, name, img):
            d = os.path.join(base, sub)
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, name), cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR))
        for i in range(n_train):
            save("train/good", f"{i:03d}.png", _surface(kind, size, rng))
        for i in range(n_test_good):
            save("test/good", f"{i:03d}.png", _surface(kind, size, rng))
        for dtype in SYNTH_DEFECTS:
            for i in range(n_test_per_defect):
                img, mask = _defect(_surface(kind, size, rng), dtype, rng)
                save(f"test/{dtype}", f"{i:03d}.png", img)
                d = os.path.join(base, "ground_truth", dtype)
                os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, f"{i:03d}_mask.png"), mask * 255)
