"""Evaluate trained models: image AUROC, pixel AUROC, defect-type accuracy.

    python scripts/evaluate_mvtec.py --data datasets/mvtec_ad --models models/mvtec_ad --out docs/eval_mvtec

Writes results/metrics.json, results/metrics.md and example heatmap panels.
Defect-type accuracy is measured only on the held-out half of defective
images that train.py did not show the classifier.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from anomaly_vision import data  # noqa: E402
from anomaly_vision.classifier import DefectClassifier  # noqa: E402
from anomaly_vision.features import PatchFeatureExtractor  # noqa: E402
from anomaly_vision.heatmap import panel  # noqa: E402
from anomaly_vision.patchcore import PatchCore  # noqa: E402
from anomaly_vision.pipeline import analyze_paths  # noqa: E402


def pixel_auroc(maps, masks, max_pixels: int = 2_000_000, seed: int = 0) -> float:
    s = np.concatenate([m.ravel() for m in maps])
    g = np.concatenate([k.ravel() for k in masks])
    if len(s) > max_pixels:  # subsample for memory; AUROC is stable under this
        idx = np.random.default_rng(seed).choice(len(s), max_pixels, replace=False)
        s, g = s[idx], g[idx]
    return float(roc_auc_score(g, s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results")
    ap.add_argument("--categories", default="")
    ap.add_argument("--examples", type=int, default=2, help="heatmap panels per defect type")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "heatmaps"), exist_ok=True)

    cats = args.categories.split(",") if args.categories else sorted(os.listdir(args.models))
    extractor = None
    all_metrics = {}
    for cat in cats:
        mdir = os.path.join(args.models, cat)
        model = PatchCore.load(mdir, extractor)
        extractor = model.extractor
        with open(os.path.join(mdir, "train_info.json")) as f:
            info = json.load(f)
        tests = data.test_samples(args.data, cat)
        res = analyze_paths(model, [s.path for s in tests])
        labels = np.array([s.label for s in tests])
        scores = np.array([r["raw_score"] for r in res])
        masks = [data.read_mask(s.mask_path, r["raw_map"].shape) for s, r in zip(tests, res)]
        m = {
            "n_test": len(tests), "n_defective": int(labels.sum()),
            "image_auroc": float(roc_auc_score(labels, scores)),
            "pixel_auroc": pixel_auroc([r["raw_map"] for r in res], masks),
        }
        # Decision metrics at the calibrated threshold (score01 >= 0.5), on images
        # not used for threshold tuning or classifier training.
        norm = lambda p: os.path.normcase(os.path.abspath(p))  # noqa: E731
        held = {norm(p) for p in info.get("classifier_holdout", []) + info.get("good_holdout", [])}
        if "good_holdout" in info:
            ev = [i for i, s in enumerate(tests) if norm(s.path) in held]
        else:
            ev = list(range(len(tests)))
        ev_lab = labels[ev].astype(bool)
        pred = np.array([res[i]["score01"] >= 0.5 for i in ev])
        m["threshold_mode"] = info.get("threshold_mode", "normal_only")
        m["threshold_eval_n"] = len(ev)
        m["threshold_accuracy"] = float((pred == ev_lab).mean())
        m["threshold_recall"] = float(pred[ev_lab].mean()) if ev_lab.any() else float("nan")
        m["threshold_false_positive_rate"] = float(pred[~ev_lab].mean()) if (~ev_lab).any() else float("nan")
        tp = fp = fn = 0
        for i in ev:
            if not tests[i].label:
                continue
            pm = res[i]["map01"] >= 0.5
            gm = masks[i].astype(bool)
            tp += int(np.count_nonzero(pm & gm))
            fp += int(np.count_nonzero(pm & ~gm))
            fn += int(np.count_nonzero(~pm & gm))
        m["pixel_f1"] = float(2 * tp / (2 * tp + fp + fn)) if (tp + fp + fn) else float("nan")

        hold = {norm(p) for p in info.get("classifier_holdout", [])}
        if os.path.exists(os.path.join(mdir, "classifier.pkl")) and hold:
            clf = DefectClassifier.load(mdir)
            idx = [i for i, s in enumerate(tests) if norm(s.path) in hold]
            X = np.stack([res[i]["clf_input"] for i in idx])
            y = [tests[i].defect_type for i in idx]
            yp, _ = clf.predict(X)
            m["defect_type_accuracy"] = float(accuracy_score(y, yp))
            m["defect_type_n_holdout"] = len(idx)
            m["defect_type_classes"] = clf.classes_
            m["defect_type_confusion"] = confusion_matrix(y, yp, labels=clf.classes_).tolist()
            m["defect_type_chance"] = 1.0 / len(clf.classes_)

        # Example panels.
        seen: dict[str, int] = {}
        for s, r, k in zip(tests, res, masks):
            if seen.get(s.defect_type, 0) >= args.examples:
                continue
            seen[s.defect_type] = seen.get(s.defect_type, 0) + 1
            bgr = cv2.imread(s.path)
            lab = f"{s.defect_type} | score {r['score01']:.2f}"
            img = panel(bgr, r["map01"], k if s.label else None, label=lab)
            name = f"{cat}_{s.defect_type}_{os.path.splitext(os.path.basename(s.path))[0]}.png"
            cv2.imwrite(os.path.join(args.out, "heatmaps", name), img)
        all_metrics[cat] = m
        print(f"[{cat}] image AUROC {m['image_auroc']:.3f}  pixel AUROC {m['pixel_auroc']:.3f}  "
              f"type acc {m.get('defect_type_accuracy', float('nan')):.3f}", flush=True)

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)
    lines = ["| Category | Image AUROC | Pixel AUROC | Acc @ threshold | Recall | FPR | Pixel F1 | "
             "Defect type acc (held-out) |",
             "|---|---|---|---|---|---|---|---|"]
    for c, m in all_metrics.items():
        ta = m.get("defect_type_accuracy")
        lines.append(f"| {c} | {m['image_auroc']:.3f} | {m['pixel_auroc']:.3f} | "
                     f"{m['threshold_accuracy']:.3f} | {m['threshold_recall']:.3f} | "
                     f"{m['threshold_false_positive_rate']:.3f} | {m['pixel_f1']:.3f} | "
                     f"{'-' if ta is None else f'{ta:.3f} (n={m['defect_type_n_holdout']})'} |")
    if all_metrics:
        mean = lambda k: np.nanmean([m[k] for m in all_metrics.values() if k in m])  # noqa: E731
        lines.append(f"| **mean** | {mean('image_auroc'):.3f} | {mean('pixel_auroc'):.3f} | "
                     f"{mean('threshold_accuracy'):.3f} | {mean('threshold_recall'):.3f} | "
                     f"{mean('threshold_false_positive_rate'):.3f} | {mean('pixel_f1'):.3f} | "
                     f"{mean('defect_type_accuracy'):.3f} |")
        modes = sorted({m.get("threshold_mode", "normal_only") for m in all_metrics.values()})
        lines += ["", f"Threshold mode: {', '.join(modes)}. Acc @ threshold, Recall, FPR and Pixel F1 use "
                  "held-out test images only (not used for threshold tuning or classifier training); "
                  "AUROCs use the full test set. Mean defect type acc is the unweighted mean over "
                  "categories with a classifier."]
    with open(os.path.join(args.out, "metrics.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
