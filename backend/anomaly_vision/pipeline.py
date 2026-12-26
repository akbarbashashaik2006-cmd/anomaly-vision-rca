"""Feature caching shared by training, evaluation and inference."""
from __future__ import annotations

import cv2
import numpy as np

from .classifier import classifier_input, pooled_defect_feature
from .data import read_rgb
from .patchcore import PatchCore


def analyze_paths(model: PatchCore, paths: list[str], batch: int = 16) -> list[dict]:
    """Score images and keep everything later stages need."""
    out = []
    for i in range(0, len(paths), batch):
        rgbs = [read_rgb(p) for p in paths[i:i + batch]]
        scores, maps, feats, patch = model.score(rgbs, return_features=True)
        for j, rgb in enumerate(rgbs):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            amap01 = model.normalize_map(maps[j])
            pooled = pooled_defect_feature(feats[j], patch[j])
            out.append({
                "path": paths[i + j],
                "raw_score": float(scores[j]),
                "score01": model.normalize_score(float(scores[j])),
                "raw_map": maps[j],
                "map01": amap01,
                "pooled": pooled,
                "clf_input": classifier_input(pooled, amap01, bgr),
            })
    return out
