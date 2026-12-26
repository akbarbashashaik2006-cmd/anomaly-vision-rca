"""VisionBackend for the six-agent workflow (root-cause-workflow/rca/vision.py).

Contract:
  name: str                                   (no "stub" prefix)
  anomaly_map(image_bgr) -> HxW float32 in [0, 1]; 0.5 = calibrated threshold
  embed(image_bgr, bbox=[x, y, w, h]) -> L2-normalized float32, len EMBED_DIM (64)
Extras:
  image_score(image_bgr) -> float in [0, 1]   (>= 0.5 means defective)
  classify(image_bgr, bbox=None) -> {defect_type, confidence, scores}

One model directory per product category (as written by scripts/train.py).
"""
from __future__ import annotations

import hashlib
import os

import cv2
import numpy as np

from .classifier import (EMBED_DIM, DefectClassifier, classifier_input,
                         pooled_defect_feature, region_pooled_feature)
from .patchcore import PatchCore


class PatchCoreVisionBackend:
    def __init__(self, model_dir: str):
        self.model = PatchCore.load(model_dir)
        self.category = os.path.basename(os.path.normpath(model_dir))
        self.name = f"patchcore-wrn50-{self.category}"
        clf_path = os.path.join(model_dir, "classifier.pkl")
        self.classifier = DefectClassifier.load(model_dir) if os.path.exists(clf_path) else None
        self._cache: dict[str, dict] = {}

    def _analyze(self, image_bgr: np.ndarray) -> dict:
        key = hashlib.sha1(image_bgr.tobytes()).hexdigest() + str(image_bgr.shape)
        if key not in self._cache:
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            scores, maps, feats, patch = self.model.score([rgb], return_features=True)
            self._cache = {key: {  # keep only the latest image
                "raw_score": float(scores[0]),
                "map01": self.model.normalize_map(maps[0]),
                "feats": feats[0], "patch": patch[0],
            }}
        return self._cache[key]

    # --- contract -----------------------------------------------------------
    def anomaly_map(self, image_bgr: np.ndarray) -> np.ndarray:
        return self._analyze(image_bgr)["map01"].copy()

    def embed(self, image_bgr: np.ndarray, bbox: list[int] | None = None) -> np.ndarray:
        a = self._analyze(image_bgr)
        if bbox is None:
            pooled = pooled_defect_feature(a["feats"], a["patch"])
        else:
            pooled = region_pooled_feature(a["feats"], self.model.grid, image_bgr.shape[:2], bbox)
        if self.classifier is None or self.classifier.pca is None:
            v = cv2.resize(pooled.reshape(1, -1), (EMBED_DIM, 1), interpolation=cv2.INTER_AREA)[0]
            return (v / (np.linalg.norm(v) + 1e-6)).astype(np.float32)
        return self.classifier.embed(pooled)

    # --- extras -------------------------------------------------------------
    def image_score(self, image_bgr: np.ndarray) -> float:
        return self.model.normalize_score(self._analyze(image_bgr)["raw_score"])

    def classify(self, image_bgr: np.ndarray, bbox: list[int] | None = None) -> dict | None:
        if self.classifier is None:
            return None
        a = self._analyze(image_bgr)
        amap, patch = a["map01"], a["patch"]
        if bbox is not None:
            # Restrict to the region (with a margin) so each region is classified on its own.
            x, y, w, h = bbox
            pad = max(8, int(0.25 * max(w, h)))
            keep = np.zeros(amap.shape, bool)
            keep[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = True
            amap = np.where(keep, amap, 0).astype(np.float32)
            gh, gw = self.model.grid
            keep_grid = cv2.resize(keep.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST).ravel() > 0
            if keep_grid.any():
                patch = np.where(keep_grid, patch, patch.min())
        pooled = pooled_defect_feature(a["feats"], patch)
        labels, proba = self.classifier.predict(classifier_input(pooled, amap, image_bgr)[None])
        scores = {c: round(float(p), 4) for c, p in zip(self.classifier.classes_, proba[0])}
        return {"defect_type": labels[0], "confidence": float(proba[0].max()), "scores": scores}
