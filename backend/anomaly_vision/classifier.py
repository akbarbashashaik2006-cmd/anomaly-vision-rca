"""Defect type classifier on top of the PatchCore features.

For each image the patch features are pooled with weights from the anomaly
map (so the vector describes the defect, not the background), then joined to
shape/colour descriptors of the main region. A standardized logistic
regression maps that to a defect type. A 64-d PCA of the pooled vector is
the retrieval embedding for FAISS similarity search.
"""
from __future__ import annotations

import os
import pickle

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .heatmap import region_shape_features

EMBED_DIM = 64


def pooled_defect_feature(patch_feats: np.ndarray, patch_scores: np.ndarray,
                          temperature: float = 0.1) -> np.ndarray:
    """(P, D) features, (P,) scores -> (D,) anomaly-weighted mean."""
    s = (patch_scores - patch_scores.max()) / (temperature * (patch_scores.std() + 1e-6))
    w = np.exp(s)
    w /= w.sum()
    return (w[:, None] * patch_feats).sum(0).astype(np.float32)


def region_pooled_feature(patch_feats: np.ndarray, grid: tuple[int, int], image_hw: tuple[int, int],
                          bbox: list[int]) -> np.ndarray:
    """(P, D) features pooled over a pixel bbox (x, y, w, h)."""
    gh, gw = grid
    h, w = image_hw
    x, y, bw, bh = bbox
    x0, x1 = int(x / w * gw), int(np.ceil((x + bw) / w * gw))
    y0, y1 = int(y / h * gh), int(np.ceil((y + bh) / h * gh))
    f = patch_feats.reshape(gh, gw, -1)[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
    return f.reshape(-1, f.shape[-1]).mean(0).astype(np.float32)


def classifier_input(pooled: np.ndarray, amap01: np.ndarray, image_bgr: np.ndarray) -> np.ndarray:
    shape = region_shape_features(amap01, image_bgr)
    # Shape features are few; repeat-weight them so they are not drowned out
    # by 1024 feature dims after standardization. GUESS: x8.
    return np.concatenate([pooled, np.tile(shape, 8)])


class DefectClassifier:
    def __init__(self, C: float = 0.5):
        self.model = make_pipeline(StandardScaler(),
                                   LogisticRegression(C=C, max_iter=3000))
        self.pca: PCA | None = None
        self.classes_: list[str] = []

    def fit(self, X: np.ndarray, y: list[str], pooled_for_pca: np.ndarray) -> "DefectClassifier":
        self.model.fit(X, y)
        self.classes_ = list(self.model.classes_)
        n_comp = min(EMBED_DIM, len(pooled_for_pca), pooled_for_pca.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=0).fit(pooled_for_pca)
        return self

    def predict(self, X: np.ndarray) -> tuple[list[str], np.ndarray]:
        proba = self.model.predict_proba(X)
        return [self.classes_[i] for i in proba.argmax(1)], proba

    def embed(self, pooled: np.ndarray) -> np.ndarray:
        z = self.pca.transform(pooled.reshape(1, -1))[0].astype(np.float32)
        z = np.pad(z, (0, EMBED_DIM - z.size))
        return z / (np.linalg.norm(z) + 1e-6)

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "classifier.pkl"), "wb") as f:
            pickle.dump({"model": self.model, "pca": self.pca, "classes": self.classes_}, f)

    @classmethod
    def load(cls, directory: str) -> "DefectClassifier":
        # Only load classifier files you produced yourself: pickle runs code.
        with open(os.path.join(directory, "classifier.pkl"), "rb") as f:
            d = pickle.load(f)
        obj = cls()
        obj.model, obj.pca, obj.classes_ = d["model"], d["pca"], d["classes"]
        return obj
