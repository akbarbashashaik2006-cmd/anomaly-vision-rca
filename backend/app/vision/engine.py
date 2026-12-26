"""Vision engine: one shared Wide-ResNet50 backbone, one PatchCore memory bank +
defect classifier per product category, and a nearest-centroid product
recogniser so users can upload an image without choosing its category.

Wraps the trained `anomaly_vision` package (PatchCore + logistic-regression
defect classifier) that lives next to this app in backend/anomaly_vision.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from anomaly_vision.classifier import (EMBED_DIM, DefectClassifier, classifier_input,
                                       pooled_defect_feature)
from anomaly_vision.features import PatchFeatureExtractor
from anomaly_vision.heatmap import colorize, defect_mask, overlay, visible_map
from anomaly_vision.patchcore import PatchCore

from ..core.config import settings
from ..core.paths import model_dir, model_dirs, resolve_data_path

log = logging.getLogger("engine")
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class CategoryModel:
    name: str
    patchcore: PatchCore
    classifier: DefectClassifier | None
    classes: list[str]
    calibration: dict


class VisionEngine:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self._lock = threading.Lock()
        self._extractor: PatchFeatureExtractor | None = None
        self._models: dict[str, CategoryModel] = {}
        self._centroids: dict[str, np.ndarray] | None = None
        self.categories = sorted(model_dirs())
        if not self.categories:
            log.warning("No trained models found in %s", self.models_dir)

    # ------------------------------------------------------------ loading
    @property
    def extractor(self) -> PatchFeatureExtractor:
        if self._extractor is None:
            cfg = json.loads((model_dir(self.categories[0]) / "patchcore.json").read_text())["config"]
            t = time.time()
            self._extractor = PatchFeatureExtractor(cfg["image_size"], cfg["embed_dim"])
            log.info("Backbone loaded on %s in %.1fs", self._extractor.device, time.time() - t)
        return self._extractor

    @property
    def device(self) -> str:
        return str(self.extractor.device)

    def model(self, category: str) -> CategoryModel:
        if category not in self.categories:
            raise KeyError(f"Unknown category '{category}'. Known: {', '.join(self.categories)}")
        if category not in self._models:
            d = model_dir(category)
            pc = PatchCore.load(str(d), extractor=self.extractor)
            clf = DefectClassifier.load(str(d)) if (d / "classifier.pkl").exists() else None
            classes = list(clf.classes_) if clf is not None else []
            if not classes:
                info = d / "train_info.json"
                if info.exists():
                    classes = json.loads(info.read_text()).get("classes", [])
            self._models[category] = CategoryModel(category, pc, clf, classes, pc.calibration)
        return self._models[category]

    def warmup(self, categories: list[str] | None = None) -> None:
        for c in categories or self.categories:
            self.model(c)
        self._ensure_centroids()

    # --------------------------------------------------- product recogniser
    def _global_descriptor(self, rgbs: list[np.ndarray]) -> np.ndarray:
        feats, _ = self.extractor(rgbs)
        g = feats.numpy().mean(1)
        return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)

    def _ensure_centroids(self) -> dict[str, np.ndarray]:
        if self._centroids is not None:
            return self._centroids
        cache = settings.data_dir / "category_prototypes.npz"
        old: dict[str, np.ndarray] = {}
        if cache.exists():
            with np.load(cache) as z:  # close the file: an open handle blocks rewriting it on Windows
                old = {k: z[k] for k in z.files}
            if set(old) == set(self.categories):
                self._centroids = old
                return self._centroids
        protos: dict[str, np.ndarray] = {}
        for c in self.categories:
            if c in old:  # keep prototypes already computed
                protos[c] = old[c]
                continue
            files = self._good_files(c)
            if not files:  # no dataset: fall back to whatever the seed history holds
                files = sorted(p for p in (settings.samples_dir).glob(f"{c}__*") if p.suffix.lower() in IMG_EXT)
            if files:
                rgbs = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files]
                protos[c] = self._global_descriptor(rgbs).astype(np.float32)
        np.savez(cache, **protos)
        self._centroids = protos
        return protos

    def _good_files(self, c: str) -> list[Path]:
        """Up to 12 normal training photos of a product, from whichever dataset it was trained on."""
        roots = [settings.dataset_dir / c / "train" / "good", settings.data_dir / "user_products" / c / "good"]
        info = model_dir(c) / "train_info.json"
        if info.exists():
            root = json.loads(info.read_text()).get("dataset_root")
            if root:
                roots.insert(0, resolve_data_path(root) / "train" / "good")
        for good in roots:
            if good.exists():
                files = sorted(p for p in good.glob("*") if p.suffix.lower() in IMG_EXT)
                if files:
                    return files[:: max(1, len(files) // 12)][:12]
        return []

    def register_category(self, name: str, good_rgbs: list[np.ndarray]) -> None:
        """Add a newly trained product to auto-detect (caller holds the lock)."""
        self._models.pop(name, None)
        if name not in self.categories:
            self.categories = sorted([*self.categories, name])
        protos = self._ensure_centroids()
        protos[name] = self._global_descriptor(good_rgbs).astype(np.float32)
        np.savez(settings.data_dir / "category_prototypes.npz", **protos)

    def unregister_category(self, name: str) -> None:
        self._models.pop(name, None)
        self.categories = [c for c in self.categories if c != name]
        if self._centroids is not None:
            self._centroids.pop(name, None)
            np.savez(settings.data_dir / "category_prototypes.npz", **self._centroids)

    @property
    def min_similarity(self) -> float:
        """Below this cosine similarity to every known product the image is 'unknown product'."""
        return settings.min_product_similarity

    def recognise(self, rgb: np.ndarray, with_similarity: bool = False):
        """Closest known product. Returns (category, probability, top-3) and, if asked,
        the raw cosine similarity so callers can reject images of unknown objects."""
        with self._lock:  # requests now run in parallel threads; the backbone and prototypes are shared
            protos = self._ensure_centroids()
            if not protos:
                raise RuntimeError("Cannot auto-detect the product: no reference images. Choose a category.")
            g = self._global_descriptor([rgb])[0]
            sims = {c: float((p @ g).max()) for c, p in protos.items()}
        names = list(sims)
        s = np.array([sims[n] for n in names])
        # Temperature 150: on 945 held-out images (incl. JPEG/lighting/blur/crop variants) the top-1 vs top-2
        # similarity gap was >= 0.021 and recognition was 100% correct, so the hardest case still shows ~95%.
        prob = np.exp((s - s.max()) * 150)
        prob /= prob.sum()
        order = np.argsort(-prob)
        top = {names[i]: round(float(prob[i]), 4) for i in order[:3]}
        out = (names[order[0]], float(prob[order[0]]), top)
        return (*out, float(s.max())) if with_similarity else out

    # ------------------------------------------------------------ analysis
    def analyze(self, image_bgr: np.ndarray, category: str) -> dict:
        """Everything the agents need from the image, computed once."""
        with self._lock:  # GPU + FAISS: one image at a time
            m = self.model(category)
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            t = time.time()
            scores, maps, feats, patch = m.patchcore.score([rgb], return_features=True)
            map01 = m.patchcore.normalize_map(maps[0])
            score01 = float(m.patchcore.normalize_score(float(scores[0])))
            pooled = pooled_defect_feature(feats[0], patch[0])
            clf = None
            if m.classifier is not None:
                labels, proba = m.classifier.predict(classifier_input(pooled, map01, image_bgr)[None])
                clf = {"label": labels[0], "confidence": float(proba[0].max()),
                       "scores": {c: float(p) for c, p in zip(m.classifier.classes_, proba[0])}}
            if m.classifier is not None and m.classifier.pca is not None:
                emb = m.classifier.embed(pooled)
            else:
                v = cv2.resize(pooled.reshape(1, -1), (EMBED_DIM, 1), interpolation=cv2.INTER_AREA)[0]
                emb = (v / (np.linalg.norm(v) + 1e-6)).astype(np.float32)
            return {
                "category": category,
                "raw_score": float(scores[0]),
                "score01": score01,
                "map01": map01.astype(np.float32),
                "classification": clf,
                "embedding": np.asarray(emb, np.float32),
                "regions": extract_regions(map01),
                "inference_ms": (time.time() - t) * 1000,
                "calibration": m.calibration,
            }


# ---------------------------------------------------------------- helpers
def _location(cx: float, cy: float) -> str:
    v = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    h = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    return "center" if (v, h) == ("middle", "center") else f"{v}-{h}"


def extract_regions(map01: np.ndarray, threshold: float = 0.5, max_regions: int = 6,
                    min_area: float = 0.0002) -> list[dict]:
    """Connected regions above the calibrated threshold, strongest first (min_area: fraction of the image)."""
    h, w = map01.shape
    mask = defect_mask(map01, threshold)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < min_area * h * w:
            continue
        comp = labels == i
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        if len(cnt) >= 5:
            _, (a, b), _ = cv2.minAreaRect(cnt)
            elong = float(max(a, b) / max(1.0, min(a, b)))
        else:
            elong = 1.0
        cx, cy = cents[i]
        tight = [x, y, bw, bh]
        side = max(16, int(0.03 * max(h, w)))  # a 7x8 px defect on a 768 px photo is invisible: draw a findable box
        if bw < side:
            x, bw = max(0, min(w - side, int(cx - side / 2))), min(side, w)
        if bh < side:
            y, bh = max(0, min(h - side, int(cy - side / 2))), min(side, h)
        regions.append({
            "bbox": [x, y, bw, bh],
            "defect_bbox": tight,
            "area_pct": 100.0 * area / (h * w),
            "peak": float(map01[comp].max()),
            "mean": float(map01[comp].mean()),
            "elongation": round(elong, 2),
            "centroid": [float(cx / w), float(cy / h)],
            "location": _location(cx / w, cy / h),
        })
    regions.sort(key=lambda r: -r["peak"])
    return regions[:max_regions]


def marked_map(map01: np.ndarray, flagged: bool) -> tuple[np.ndarray, list[dict]]:
    """The map to draw and the defect regions, consistent with the verdict: a defective part always gets its
    hottest area marked, a part that passed gets no defect regions."""
    if not flagged:
        return map01, []
    m = visible_map(map01, True)
    return m, (extract_regions(m) or extract_regions(m, min_area=0.0, max_regions=1))  # a tiny defect still counts


def save_visuals(image_bgr: np.ndarray, map01: np.ndarray, stem: str, label: str | None = None,
                 marks: bool = True, regions: list[dict] | None = None) -> dict[str, str]:
    """original / heatmap / overlay / transparent heat layer, as media URLs.
    marks=False (part passed): heat only, no defect outlines or boxes. Pass the regions the result reports, so the
    picture shows exactly the same boxes as the page."""
    out = settings.media_dir
    h, w = image_bgr.shape[:2]
    heat = colorize(map01)
    ov = overlay(image_bgr, map01, label=None, outline=marks)
    if regions is None:
        regions = extract_regions(map01) if marks else []
    for (x, y, bw, bh) in (r["bbox"] for r in (regions if marks else [])):
        cv2.rectangle(ov, (x, y), (x + bw, y + bh), (0, 255, 255), max(1, w // 300), cv2.LINE_AA)
    # RGBA heat layer: alpha grows with anomaly so normal areas stay see-through.
    alpha = (np.clip((map01 - 0.2) / 0.5, 0, 1) * 235).astype(np.uint8)
    rgba = np.dstack([heat, alpha])
    files = {"image_url": (f"{stem}_orig.jpg", image_bgr), "heatmap_url": (f"{stem}_heat.jpg", heat),
             "overlay_url": (f"{stem}_overlay.jpg", ov), "heat_rgba_url": (f"{stem}_heat.png", rgba)}
    urls = {}
    for key, (name, img) in files.items():
        params = [cv2.IMWRITE_JPEG_QUALITY, 90] if name.endswith(".jpg") else []
        cv2.imwrite(str(out / name), img, params)
        urls[key] = f"/media/{name}"
    return urls


_engine: VisionEngine | None = None


def get_engine() -> VisionEngine:
    global _engine
    if _engine is None:
        _engine = VisionEngine(settings.models_dir)
    return _engine
