"""Fit PatchCore + defect classifier per category.

    python scripts/train_mvtec.py --data datasets/mvtec_ad --out models/mvtec_ad [--categories bottle,screw]

Per category:
  1. Hold out 10% of train/good for calibration (GUESS; min 5 images).
  2. Fit the PatchCore memory bank on the rest; calibrate the [0,1] scale.
  3. Split defective test images 50/50 per type (seeded). Fit the defect
     classifier on the first half; evaluate.py scores the second half.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from anomaly_vision import data  # noqa: E402
from anomaly_vision.classifier import DefectClassifier  # noqa: E402
from anomaly_vision.data import read_rgb  # noqa: E402
from anomaly_vision.features import PatchFeatureExtractor  # noqa: E402
from anomaly_vision.patchcore import PatchCore, PatchCoreConfig  # noqa: E402
from anomaly_vision.pipeline import analyze_paths  # noqa: E402


def split_defects(samples, seed: int):
    rng = np.random.default_rng(seed)
    train, hold = [], []
    by_type: dict[str, list] = {}
    for s in samples:
        if s.label:
            by_type.setdefault(s.defect_type, []).append(s)
    for t, items in sorted(by_type.items()):
        idx = rng.permutation(len(items))
        k = max(1, len(items) // 2)
        train += [items[i] for i in idx[:k]]
        hold += [items[i] for i in idx[k:]]
    return train, hold


def split_good(samples, seed):
    good = [s for s in samples if not s.label]
    idx = np.random.default_rng(seed + 1).permutation(len(good))
    k = len(good) // 2
    return [good[i] for i in idx[:k]], [good[i] for i in idx[k:]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="models")
    ap.add_argument("--categories", default="")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--max-train", type=int, default=0, help="cap train images (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default=None, help="local backbone .pth (optional)")
    ap.add_argument("--threshold-mode", choices=["tuned", "normal_only"], default="tuned")
    args = ap.parse_args()

    cats = args.categories.split(",") if args.categories else data.categories(args.data)
    extractor = PatchFeatureExtractor(args.image_size, weights_path=args.weights)
    for cat in cats:
        t0 = time.time()
        rng = np.random.default_rng(args.seed)
        good = data.train_samples(args.data, cat)
        order = rng.permutation(len(good))
        n_cal = max(5, len(good) // 10)
        cal = [good[i].path for i in order[:n_cal]]
        fit = [good[i].path for i in order[n_cal:]]
        if args.max_train:
            fit = fit[:args.max_train]
        cfg = PatchCoreConfig(image_size=args.image_size, coreset_ratio=args.coreset, seed=args.seed)
        model = PatchCore(cfg, extractor)
        model.fit([read_rgb(p) for p in fit])
        model.calibrate([read_rgb(p) for p in cal])
        out_dir = os.path.join(args.out, cat)
        tests = data.test_samples(args.data, cat)
        clf_train, clf_hold = split_defects(tests, args.seed)
        good_tune, good_hold = split_good(tests, args.seed)
        res = analyze_paths(model, [s.path for s in clf_train])
        if args.threshold_mode == "tuned" and clf_train and good_tune:
            res_good = analyze_paths(model, [s.path for s in good_tune])
            both = res + res_good
            samples = clf_train + good_tune
            model.tune_thresholds(np.array([r["raw_score"] for r in both]), np.array([s.label for s in samples]),
                [r["raw_map"] for r in both],
                [data.read_mask(s.mask_path, r["raw_map"].shape) for s, r in zip(samples, both)], seed=args.seed)
            res = analyze_paths(model, [s.path for s in clf_train])
        model.save(out_dir)
        info = {"category": cat, "n_fit": len(fit), "n_calibration": len(cal),
                "memory_bank": int(model.memory.shape[0]), "calibration": model.calibration,
                "threshold_mode": model.calibration.get("mode", "normal_only"),
                "classifier_train": [s.path for s in clf_train], "classifier_holdout": [s.path for s in clf_hold],
                "good_tune": [s.path for s in good_tune], "good_holdout": [s.path for s in good_hold]}
        if len({s.defect_type for s in clf_train}) >= 2:
            X = np.stack([r["clf_input"] for r in res])
            y = [s.defect_type for s in clf_train]
            # PCA for retrieval embeddings: defect vectors + a few normal ones.
            normal = analyze_paths(model, cal)
            pooled = np.stack([r["pooled"] for r in res + normal])
            DefectClassifier().fit(X, y, pooled).save(out_dir)
            info["classes"] = sorted(set(y))
        with open(os.path.join(out_dir, "train_info.json"), "w") as f:
            json.dump(info, f, indent=2)
        print(f"[{cat}] fit={len(fit)} bank={model.memory.shape[0]} "
              f"classifier_train={len(clf_train)} time={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
