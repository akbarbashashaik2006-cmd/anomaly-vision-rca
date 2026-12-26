"""Train + evaluate PatchCore models for an extra dataset in MVTec layout (VisA, MPDD, BTAD, ...).

    python scripts/train_extra.py --data <root> --dataset "VisA" --prefix visa --license "CC BY 4.0" [--max-train 300]

Same recipe as vision-model/scripts/train.py (which trained the 15 MVTec products):
  * 10% of train/good (min 5) calibrates the score scale; the rest builds the memory bank
    (capped at --max-train images; VisA has up to 900 normal photos per product).
  * Defective test images are split 50/50 per type: one half tunes the threshold (with the good
    "tune" half) and trains the defect-type classifier; the other half + the good "holdout" half
    are never seen in training and give the accuracy / recall / false-alarm numbers.
Models go to models/<prefix>/<prefix>_<category>; train_info.json holds project-relative image paths, the dataset
name, licence and the held-out metrics ("eval"), which the Data page shows.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from anomaly_vision import data  # noqa: E402
from anomaly_vision.classifier import DefectClassifier  # noqa: E402
from anomaly_vision.data import read_rgb  # noqa: E402
from anomaly_vision.features import PatchFeatureExtractor  # noqa: E402
from anomaly_vision.patchcore import PatchCore, PatchCoreConfig  # noqa: E402
from anomaly_vision.pipeline import analyze_paths  # noqa: E402
from app.core.paths import to_project_relative as rel  # noqa: E402


PRODUCT_INFO = {
    # VisA
    "candle": ("Candles (4 per image)", "paraffin wax", "moulding, wick insertion, packaging"),
    "capsules": ("Green capsules (many)", "gelatin", "capsule filling and sorting"),
    "cashew": ("Cashew nut", "food product", "roasting, sorting"),
    "chewinggum": ("Chewing gum", "food product", "forming, cutting"),
    "fryum": ("Fryum snack", "food product", "extrusion, frying"),
    "macaroni1": ("Macaroni (4, plain background)", "durum pasta", "extrusion, drying"),
    "macaroni2": ("Macaroni (4, textured background)", "durum pasta", "extrusion, drying"),
    "pcb1": ("PCB 1 (sensor board)", "FR-4 + components", "SMT/THT assembly, soldering"),
    "pcb2": ("PCB 2 (sensor board)", "FR-4 + components", "SMT/THT assembly, soldering"),
    "pcb3": ("PCB 3 (sensor board)", "FR-4 + components", "SMT/THT assembly, soldering"),
    "pcb4": ("PCB 4 (LED board)", "FR-4 + components", "SMT assembly, soldering"),
    "pipe_fryum": ("Pipe fryum snack", "food product", "extrusion, frying"),
    # MPDD (metal parts)
    "bracket_black": ("Bracket, black", "painted steel sheet", "stamping, bending, powder coating"),
    "bracket_brown": ("Bracket, brown", "painted steel sheet", "stamping, bending, assembly"),
    "bracket_white": ("Bracket, white", "painted steel sheet", "stamping, bending, painting"),
    "connector": ("Metal connector", "steel", "stamping, assembly"),
    "metal_plate": ("Metal plate", "steel plate", "cutting, surface treatment"),
    "tubes": ("Metal tubes", "steel tube", "drawing, cutting, bending"),
    # BTAD
    "01": ("BTAD product 01 (textured body)", "industrial part", "-"),
    "02": ("BTAD product 02 (surface)", "industrial part", "-"),
    "03": ("BTAD product 03 (surface)", "industrial part", "-"),
}


def split_defects(samples, seed):
    rng = np.random.default_rng(seed)
    by_type: dict[str, list] = {}
    for s in samples:
        if s.label:
            by_type.setdefault(s.defect_type, []).append(s)
    train, hold = [], []
    for _, items in sorted(by_type.items()):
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


def pixel_auroc(maps, masks, max_pixels=2_000_000, seed=0):
    s = np.concatenate([m.ravel() for m in maps])
    g = np.concatenate([k.ravel() for k in masks])
    if len(s) > max_pixels:
        idx = np.random.default_rng(seed).choice(len(s), max_pixels, replace=False)
        s, g = s[idx], g[idx]
    return float(roc_auc_score(g, s)) if g.any() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--license", default="")
    ap.add_argument("--out", default="", help="default: models/<prefix>")
    ap.add_argument("--categories", default="")
    ap.add_argument("--max-train", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image-size", type=int, default=256,
                    help="input size in px; 384 is clearly better for small defects on large photos (capsules, PCBs)")
    ap.add_argument("--metrics-file", default="",
                    help="default: docs/results/metrics_<prefix>.json (point it elsewhere when training trial models)")
    args = ap.parse_args()

    args.out = args.out or str(ROOT / "models" / args.prefix)
    cats = args.categories.split(",") if args.categories else data.categories(args.data)
    extractor = PatchFeatureExtractor(args.image_size)
    summary = {}
    for cat in cats:
        t0 = time.time()
        rng = np.random.default_rng(args.seed)
        good = data.train_samples(args.data, cat)
        order = rng.permutation(len(good))
        n_cal = max(5, len(good) // 10)
        cal = [good[i].path for i in order[:n_cal]]
        fit = [good[i].path for i in order[n_cal:]][: args.max_train]
        model = PatchCore(PatchCoreConfig(image_size=args.image_size, coreset_ratio=0.01, seed=args.seed), extractor)
        model.fit([read_rgb(p) for p in fit])
        model.calibrate([read_rgb(p) for p in cal])
        t_fit = time.time() - t0

        tests = data.test_samples(args.data, cat)
        clf_train, clf_hold = split_defects(tests, args.seed)
        good_tune, good_hold = split_good(tests, args.seed)
        tune = clf_train + good_tune
        res = analyze_paths(model, [s.path for s in tune])
        model.tune_thresholds(np.array([r["raw_score"] for r in res]), np.array([s.label for s in tune]),
                              [r["raw_map"] for r in res],
                              [data.read_mask(s.mask_path, r["raw_map"].shape) for s, r in zip(tune, res)], seed=args.seed)
        name = f"{args.prefix}_{cat}"
        out_dir = os.path.join(args.out, name)
        model.save(out_dir)

        # everything scored once with the final thresholds
        all_res = analyze_paths(model, [s.path for s in tests])
        by_path = {s.path: r for s, r in zip(tests, all_res)}
        info = {"category": name, "dataset": args.dataset, "license": args.license, "source_category": cat,
                "dataset_root": rel(Path(args.data, cat)), "n_fit": len(fit), "n_calibration": len(cal),
                "n_train_available": len(good), "memory_bank": int(model.memory.shape[0]),
                "calibration": model.calibration, "threshold_mode": model.calibration.get("mode", "normal_only"),
                "classifier_train": [rel(s.path) for s in clf_train],
                "classifier_holdout": [rel(s.path) for s in clf_hold],
                "good_tune": [rel(s.path) for s in good_tune],
                "good_holdout": [rel(s.path) for s in good_hold],
                "trained_at": time.strftime("%Y-%m-%d %H:%M")}
        types = {s.defect_type for s in clf_train}
        clf = None
        if len(types) >= 2:
            X = np.stack([by_path[s.path]["clf_input"] for s in clf_train])
            normal = analyze_paths(model, cal[:40])
            pooled = np.stack([by_path[s.path]["pooled"] for s in clf_train] + [r["pooled"] for r in normal])
            clf = DefectClassifier().fit(X, [s.defect_type for s in clf_train], pooled)
            clf.save(out_dir)
            info["classes"] = sorted(types)

        labels = np.array([s.label for s in tests])
        masks = [data.read_mask(s.mask_path, r["raw_map"].shape) for s, r in zip(tests, all_res)]
        ev = [s for s in tests if s in clf_hold or s in good_hold]
        y = np.array([s.label for s in ev]).astype(bool)
        pred = np.array([by_path[s.path]["score01"] >= 0.5 for s in ev])
        m = {"n_test": len(tests), "n_defective": int(labels.sum()),
             "image_auroc": float(roc_auc_score(labels, [r["raw_score"] for r in all_res])),
             "pixel_auroc": pixel_auroc([r["raw_map"] for r in all_res], masks),
             "threshold_eval_n": len(ev), "threshold_accuracy": float((pred == y).mean()),
             "threshold_recall": float(pred[y].mean()), "threshold_false_positive_rate": float(pred[~y].mean()),
             "note": "held-out test images (not used for training or threshold tuning)"}
        hold_types = [s for s in clf_hold if s.defect_type in types]
        if clf is not None and hold_types:
            yp, _ = clf.predict(np.stack([by_path[s.path]["clf_input"] for s in hold_types]))
            m["defect_type_accuracy"] = float(accuracy_score([s.defect_type for s in hold_types], yp))
            m["defect_type_n_holdout"] = len(hold_types)
            m["defect_type_chance"] = 1.0 / len(types)
        info["eval"] = m
        info["train_seconds"] = round(time.time() - t0, 1)
        info["fit_seconds"] = round(t_fit, 1)
        with open(os.path.join(out_dir, "train_info.json"), "w") as f:
            json.dump(info, f, indent=2)
        label, material, process = PRODUCT_INFO.get(cat, (cat.replace("_", " ").title(), "-", "-"))
        with open(os.path.join(out_dir, "product.json"), "w") as f:
            json.dump({"label": label, "material": material, "process": process, "dataset": args.dataset}, f)
        summary[name] = m
        print(f"[{name}] fit={len(fit)} bank={model.memory.shape[0]} imgAUROC={m['image_auroc']:.3f} "
              f"acc={m['threshold_accuracy']:.3f} recall={m['threshold_recall']:.3f} fpr={m['threshold_false_positive_rate']:.3f} "
              f"type={m.get('defect_type_accuracy', float('nan')):.3f} time={info['train_seconds']:.0f}s", flush=True)
    out = Path(args.metrics_file) if args.metrics_file else ROOT / "docs" / "results" / f"metrics_{args.prefix}.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(summary)
    out.write_text(json.dumps(old, indent=2))


if __name__ == "__main__":
    main()
