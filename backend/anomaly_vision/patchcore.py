"""PatchCore anomaly detector: coreset memory bank + FAISS kNN scoring."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import cv2
import faiss
import numpy as np
import torch

from .features import PatchFeatureExtractor


@dataclass
class PatchCoreConfig:
    image_size: int = 256
    embed_dim: int = 1024
    coreset_ratio: float = 0.01     # fraction of training patches kept (paper: 1% ~ 10%)
    coreset_proj_dim: int = 128     # random projection used during coreset search
    knn: int = 1                    # neighbours for the patch score
    reweight_k: int = 3             # neighbours for PatchCore image-score reweighting
    blur_sigma: float = 4.0         # Gaussian smoothing of the map, in output pixels
    batch_size: int = 8
    seed: int = 0


def greedy_coreset(features: np.ndarray, n_keep: int, proj_dim: int, seed: int) -> np.ndarray:
    """Approximate k-center greedy selection (PatchCore). Returns kept indices."""
    rng = np.random.default_rng(seed)
    n, d = features.shape
    if n_keep >= n:
        return np.arange(n)
    x = torch.from_numpy(features)
    if proj_dim and proj_dim < d:
        proj = torch.from_numpy((rng.standard_normal((d, proj_dim)) / np.sqrt(proj_dim)).astype(np.float32))
        x = x @ proj
    if torch.cuda.is_available():  # thousands of passes over every training patch: much faster on the GPU
        x = x.cuda()
    # Squared distances via ||a||^2 - 2ab + ||b||^2: one matvec per step.
    sq = (x * x).sum(1)
    selected = [int(rng.integers(n))]
    min_dist = sq - 2 * x @ x[selected[0]] + sq[selected[0]]
    for _ in range(n_keep - 1):
        idx = int(torch.argmax(min_dist))
        selected.append(idx)
        min_dist = torch.minimum(min_dist, sq - 2 * x @ x[idx] + sq[idx])
    del x, sq, min_dist
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.array(selected)


class PatchCore:
    """Fit on normal images only; score any image.

    Raw scores are distances in feature space. `calibrate` records the spread of
    scores on held-out normal images so `normalize` can map them to [0, 1]
    (0.5 = the decision threshold), the contract the agent workflow expects.
    """

    def __init__(self, config: PatchCoreConfig | None = None,
                 extractor: PatchFeatureExtractor | None = None):
        self.config = config or PatchCoreConfig()
        self.extractor = extractor or PatchFeatureExtractor(self.config.image_size,
                                                            self.config.embed_dim)
        self.memory: np.ndarray | None = None
        self.index: faiss.Index | None = None
        self.grid: tuple[int, int] | None = None
        self.calibration: dict = {}

    # ------------------------------------------------------------------ fit
    def _features(self, images_rgb: list[np.ndarray]) -> np.ndarray:
        out = []
        bs = self.config.batch_size
        for i in range(0, len(images_rgb), bs):
            f, self.grid = self.extractor(images_rgb[i:i + bs])
            out.append(f.numpy())
        return np.concatenate(out).astype(np.float32)  # N, P, D

    def fit(self, images_rgb: list[np.ndarray]) -> "PatchCore":
        feats = self._features(images_rgb)
        flat = feats.reshape(-1, feats.shape[-1])
        n_keep = max(1, int(len(flat) * self.config.coreset_ratio))
        keep = greedy_coreset(flat, n_keep, self.config.coreset_proj_dim, self.config.seed)
        self.memory = np.ascontiguousarray(flat[keep])
        self._build_index()
        return self

    def _build_index(self) -> None:
        self.index = faiss.IndexFlatL2(self.memory.shape[1])
        self.index.add(self.memory)

    # ---------------------------------------------------------------- score
    def score(self, images_rgb: list[np.ndarray], return_features: bool = False):
        """Returns raw image scores (N,) and raw anomaly maps at each input's size.

        With return_features, also returns the (N, P, D) patch features and the
        (N, P) patch-level scores, which the defect classifier reuses.
        """
        feats = self._features(images_rgb)
        n, p, d = feats.shape
        k = max(self.config.knn, self.config.reweight_k)
        dist, idx = self.index.search(feats.reshape(-1, d), k)
        dist = np.sqrt(np.maximum(dist, 0)).reshape(n, p, k)
        idx = idx.reshape(n, p, k)
        patch = dist[..., :self.config.knn].mean(-1)                 # N, P
        image_scores = np.empty(n, np.float32)
        maps = []
        for i in range(n):
            j = int(np.argmax(patch[i]))
            s_star = dist[i, j, 0]
            # PatchCore reweighting (Roth et al. 2022, eq. 7): compare the test
            # patch with the neighbours of its nearest memory patch m*.
            m_star = self.memory[idx[i, j, 0]][None]
            _, nb = self.index.search(m_star, self.config.reweight_k + 1)
            d_nb = np.linalg.norm(self.memory[nb[0]] - feats[i, j][None], axis=1)
            e = np.exp(d_nb - d_nb.max())
            w = 1.0 - e[0] / e.sum()
            image_scores[i] = float(w * s_star)
            h, w_ = images_rgb[i].shape[:2]
            amap = patch[i].reshape(self.grid).astype(np.float32)
            amap = cv2.resize(amap, (w_, h), interpolation=cv2.INTER_LINEAR)
            sigma = self.config.blur_sigma * max(h, w_) / self.config.image_size
            amap = cv2.GaussianBlur(amap, (0, 0), sigma)
            maps.append(amap)
        if return_features:
            return image_scores, maps, feats, patch
        return image_scores, maps

    # ------------------------------------------------------------ calibrate
    def calibrate(self, normal_images_rgb: list[np.ndarray], quantile: float = 0.99) -> dict:
        """Set the [0, 1] scale from held-out normal images.

        GUESS: threshold = max over normal validation images of the chosen
        quantile of pixel scores, times a 1.1 margin. Map value 0.5 = threshold,
        1.0 = 2x threshold. Tune on real line data.
        """
        img_scores, maps = self.score(normal_images_rgb)
        pix = np.array([np.quantile(m, quantile) for m in maps])
        pmax = np.array([m.max() for m in maps])
        self.calibration = {
            "pixel_threshold": float(pmax.max() * 1.1),
            "pixel_floor": float(np.median(pix) * 0.5),
            "image_threshold": float(img_scores.max() * 1.1),
            "normal_image_score_mean": float(img_scores.mean()),
            "normal_image_score_std": float(img_scores.std()),
            "n_images": len(normal_images_rgb),
        }
        return self.calibration

    def tune_thresholds(self, image_scores, labels, maps, masks, max_pixels=1_000_000, seed=0):
        """Per-category thresholds from a labelled tuning split. Image: max Youden J (recall - FPR). Pixel: max pixel F1 vs masks."""
        c = dict(self.calibration)
        s = np.asarray(image_scores, np.float64)
        y = np.asarray(labels).astype(bool)
        if y.all() or (~y).all():
            return c
        cand = np.unique(s)
        mids = np.concatenate([[cand[0] - 1e-6], (cand[:-1] + cand[1:]) / 2, [cand[-1] + 1e-6]])
        best, img_thr = -2.0, c["image_threshold"]
        for t in mids:
            pred = s >= t
            j = pred[y].mean() - pred[~y].mean()
            if j > best + 1e-9:
                best, img_thr = j, float(t)
        pix = np.concatenate([m.ravel() for m in maps])
        gt = np.concatenate([k.ravel() for k in masks]).astype(bool)
        if len(pix) > max_pixels:
            idx = np.random.default_rng(seed).choice(len(pix), max_pixels, replace=False)
            pix, gt = pix[idx], gt[idx]
        pix_thr = c["pixel_threshold"]
        if gt.any():
            qs = np.quantile(pix[gt], np.linspace(0.0, 0.99, 100))
            best_f1 = -1.0
            for t in np.unique(qs):
                pred = pix >= t
                tp = np.count_nonzero(pred & gt)
                f1 = 2 * tp / (np.count_nonzero(pred) + np.count_nonzero(gt) + 1e-9)
                if f1 > best_f1:
                    best_f1, pix_thr = f1, float(t)
            c["pixel_f1_tuning"] = float(best_f1)
        c.update({"mode": "tuned",
                  "image_threshold_normal_only": self.calibration["image_threshold"],
                  "pixel_threshold_normal_only": self.calibration["pixel_threshold"],
                  "image_threshold": img_thr, "pixel_threshold": pix_thr,
                  "pixel_floor": min(c["pixel_floor"], 0.5 * pix_thr),
                  "image_youden_j_tuning": float(best), "n_tuning_images": int(len(s))})
        self.calibration = c
        return c

    def normalize_map(self, amap: np.ndarray) -> np.ndarray:
        """Raw map -> [0, 1]. 0.5 is the calibrated threshold; above it the
        scale compresses smoothly (tanh) so strong defects keep their shape
        instead of saturating into a flat blob."""
        c = self.calibration
        lo, thr = c["pixel_floor"], c["pixel_threshold"]
        span = max(thr - lo, 1e-6)
        below = 0.5 * (amap - lo) / span
        above = 0.5 + 0.5 * np.tanh((amap - thr) / (2 * span))
        return np.clip(np.where(amap <= thr, below, above), 0.0, 1.0).astype(np.float32)

    def normalize_score(self, s: float) -> float:
        """Raw image score -> [0, 1], 0.5 = calibrated threshold (same shape as maps)."""
        c = self.calibration
        thr = c["image_threshold"]
        lo = min(c["normal_image_score_mean"] - 2 * c["normal_image_score_std"], 0.5 * thr)
        span = max(thr - lo, 1e-6)
        v = 0.5 * (s - lo) / span if s <= thr else 0.5 + 0.5 * np.tanh((s - thr) / (2 * span))
        return float(np.clip(v, 0.0, 1.0))

    # ------------------------------------------------------------ save/load
    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        np.save(os.path.join(directory, "memory_bank.npy"), self.memory)
        with open(os.path.join(directory, "patchcore.json"), "w") as f:
            json.dump({"config": asdict(self.config), "grid": list(self.grid),
                       "calibration": self.calibration}, f, indent=2)

    @classmethod
    def load(cls, directory: str, extractor: PatchFeatureExtractor | None = None) -> "PatchCore":
        with open(os.path.join(directory, "patchcore.json")) as f:
            meta = json.load(f)
        cfg = PatchCoreConfig(**meta["config"])
        if extractor is None:
            extractor = PatchFeatureExtractor(cfg.image_size, cfg.embed_dim)
        else:  # reuse the loaded network at this model's input size
            extractor = extractor.with_size(cfg.image_size, cfg.embed_dim)
        obj = cls(cfg, extractor)
        obj.memory = np.load(os.path.join(directory, "memory_bank.npy"))
        obj.grid = tuple(meta["grid"])
        obj.calibration = meta["calibration"]
        obj._build_index()
        return obj
