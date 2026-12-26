"""Zero-shot inspection for products the system was never trained on (WinCLIP-style).

CLIP ViT-B/16 (OpenAI weights, via open_clip) compares the image - and many
overlapping windows of it - with text prompts such as "a photo of a flawless
bolt" vs "a photo of a damaged bolt". The share of "damaged" in each window is
spread back onto the pixels it covers to make the heatmap; the whole-image share
plus the strongest window give the anomaly score. A second set of prompts names
the likely defect type (crack, rust, broken, scratch, dent, ...).

It needs no training photos, but it is less accurate than a trained product
(see docs/zero_shot_results.md): use it to screen unknown parts, and add the
product (Add product page) when you need reliable results.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ..core.config import settings

log = logging.getLogger("zeroshot")
WEIGHTS = settings.clip_weights
CALIB = Path(settings.models_dir) / "zero_shot" / "calibration.json"

TEMPLATES = ["a photo of a {}.", "a close-up photo of a {}.", "a cropped photo of the {}.", "a bright photo of a {}.",
             "a dark photo of the {}.", "a photo of the {} for visual inspection.", "an industrial photo of a {}.",
             "a jpeg photo of a {}."]
NORMAL = ["flawless {}", "perfect {}", "unblemished {}", "{} without flaw", "{} without defect", "good {}", "intact {}"]
ANOMALOUS = ["damaged {}", "broken {}", "{} with flaw", "{} with defect", "{} with damage", "defective {}",
             "cracked {}", "rusty {}"]
DEFECTS = {
    "crack": ["{} with a crack", "cracked {}", "{} with a fine crack line"],
    "broken": ["broken {} with a missing piece", "fractured {}", "snapped {}"],
    "rust": ["rusty {}", "corroded {}", "{} covered in rust"],
    "scratch": ["scratched {}", "{} with scratches", "{} with a scratch mark"],
    "dent": ["dented {}", "bent {}", "deformed {}"],
    "contamination": ["dirty {}", "{} with stains", "{} with foreign particles"],
    "hole": ["{} with a hole", "punctured {}"],
    "missing_part": ["{} with a missing part", "incomplete {}"],
}
OBJECTS = ["bolt", "nut", "screw", "washer", "gear", "bearing", "spring", "pipe", "valve", "flange", "shaft", "pulley",
           "chain", "metal plate", "metal part", "weld", "casting", "circuit board", "electronic component", "connector",
           "cable", "wire", "bottle", "glass", "plastic part", "rubber seal", "tyre", "tile", "concrete surface", "brick",
           "wood plank", "fabric", "leather", "paper", "capsule", "pill", "nut fruit", "food product", "can", "box"]


class ZeroShot:
    def __init__(self, weights: Path = WEIGHTS):
        self.weights = Path(weights)
        self._model = None
        self._lock = threading.Lock()
        self._text_cache: dict[str, np.ndarray] = {}
        self.calibration = json.loads(CALIB.read_text()) if CALIB.exists() else {"t": 0.79, "s": 0.03}

    @property
    def available(self) -> bool:
        return self.weights.exists()

    def _load(self):
        if self._model is None:
            import open_clip
            import torch
            t = time.time()
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=str(self.weights))
            self._model = model.to(self.device).eval()
            if self.device == "cuda":
                self._model.half()
            self._tok = open_clip.get_tokenizer("ViT-B-16")
            self._mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
            self._std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)
            log.info("CLIP ViT-B/16 loaded on %s in %.1fs", self.device, time.time() - t)
        return self._model

    # ------------------------------------------------------------------ text
    def _encode_text(self, prompts: list[str]) -> np.ndarray:
        import torch
        with torch.no_grad():
            f = self._model.encode_text(self._tok(prompts).to(self.device)).float()
        f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy()

    def _class_vec(self, states: list[str], obj: str) -> np.ndarray:
        key = "|".join(states) + "#" + obj
        if key not in self._text_cache:
            f = self._encode_text([t.format(s.format(obj)) for s in states for t in TEMPLATES]).mean(0)
            self._text_cache[key] = f / np.linalg.norm(f)
        return self._text_cache[key]

    # ----------------------------------------------------------------- image
    def _encode_images(self, crops: np.ndarray) -> np.ndarray:
        import torch
        x = torch.from_numpy(crops).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self._mean) / self._std
        with torch.no_grad():
            f = self._model.encode_image(x.half() if self.device == "cuda" else x).float()
        f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy()

    @staticmethod
    def _windows(sq: np.ndarray, win: int, stride: int):
        S = sq.shape[0]
        out, boxes = [], []
        for y in range(0, S - win + 1, stride):
            for x in range(0, S - win + 1, stride):
                c = sq[y:y + win, x:x + win]
                out.append(cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA if win > 224 else cv2.INTER_CUBIC))
                boxes.append((x, y, win))
        return out, boxes

    def guess_object(self, rgb: np.ndarray) -> tuple[str, float]:
        with self._lock:
            self._load()
            f = self._encode_images(np.stack([cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)]))[0]
            T = np.stack([self._class_vec(["{}"], o) for o in OBJECTS])
            p = _softmax(100 * T @ f)
            i = int(p.argmax())
            return OBJECTS[i], float(p[i])

    def analyze(self, rgb: np.ndarray, obj: str = "object") -> dict:
        """rgb: HxWx3 uint8. Returns raw score, 0-1 calibrated score, a 0-1 map at the image size and defect-type scores."""
        with self._lock:
            self._load()
            t0 = time.time()
            h, w = rgb.shape[:2]
            S = 448
            sq = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_AREA)
            crops, boxes = [cv2.resize(sq, (224, 224), interpolation=cv2.INTER_AREA)], [(0, 0, S)]
            for win, stride in ((224, 56), (112, 56), (64, 32)):
                c, b = self._windows(sq, win, stride)
                crops += c
                boxes += b
            F = self._encode_images(np.stack(crops))
            # prompts with the guessed object name and with the generic word "object", averaged
            # (on 300 MVTec images this beat either alone: pooled AUROC 0.69 vs 0.68 / 0.67)
            p_anom = np.mean([_softmax(100 * F @ np.stack([self._class_vec(NORMAL, o), self._class_vec(ANOMALOUS, o)]).T,
                                       axis=1)[:, 1] for o in dict.fromkeys([obj, "object"])], 0)
            g = float(p_anom[0])
            # spread window scores onto pixels (mean over covering windows), per scale, then average scales
            maps = {}
            for win in (224, 112, 64):
                acc = np.zeros((S, S), np.float32)
                cnt = np.zeros((S, S), np.float32)
                for (x, y, ww), p in zip(boxes, p_anom):
                    if ww == win:
                        acc[y:y + ww, x:x + ww] += p
                        cnt[y:y + ww, x:x + ww] += 1
                maps[win] = acc / np.maximum(cnt, 1)
            # image score: how much the most "damaged-looking" 112 px window stands out from this photo's own median
            # window. Of the scores tried (whole image, window max per scale, relative scores, a small logistic
            # model fitted on MVTec), this one transferred best to unseen products (VisA / MPDD / BTAD).
            m = cv2.GaussianBlur((maps[224] + maps[112]) / 2, (0, 0), 8)
            raw = float(maps[112].max() - np.median(maps[112]))
            c = self.calibration
            score01 = float(_sigmoid((raw - c["t"]) / c["s"]))
            # heatmap: finer 112 + 64 px windows, and only what stands well above this image's own baseline
            # (CLIP rates every window of a damaged-looking photo somewhat "damaged", so an absolute cut paints it all)
            d = cv2.GaussianBlur((maps[112] + maps[64]) / 2, (0, 0), 6)
            med, top = float(np.median(d)), float(d.max())
            thr = med + 0.6 * (top - med)
            map01 = _sigmoid((d - thr) / max(0.01, (top - med) / 8)).astype(np.float32)
            if score01 < 0.5:  # not anomalous: keep the map cool, but show relative hot spots faintly
                map01 *= 0.6
            map01 = cv2.resize(map01, (w, h), interpolation=cv2.INTER_LINEAR)
            # defect type: compare the global crop + the 5 most anomalous windows with the defect prompts
            top = np.argsort(-p_anom)[:6]
            feat = F[np.unique(np.r_[0, top])].mean(0)
            feat /= np.linalg.norm(feat)
            names = list(DEFECTS)
            T = np.stack([self._class_vec(DEFECTS[k], obj) for k in names])
            pt = _softmax(100 * T @ feat)
            types = {k: float(p) for k, p in sorted(zip(names, pt), key=lambda kv: -kv[1])}
            stats = {"g": g, "type_max": float(max(types.values()))}
            for win, mp in maps.items():
                stats[f"max{win}"] = float(mp.max())
                stats[f"med{win}"] = float(np.median(mp))
                stats[f"p90_{win}"] = float(np.percentile(mp, 90))
            return {"raw_score": raw, "score01": score01, "map01": map01, "global": g, "window_max": float(m.max()), "stats": stats,
                    "defect_types": types, "embedding": F[0].astype(np.float32), "inference_ms": (time.time() - t0) * 1000}


def _softmax(x, axis=-1):
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


_zs: ZeroShot | None = None


def get_zeroshot() -> ZeroShot:
    global _zs
    if _zs is None:
        _zs = ZeroShot()
    return _zs
