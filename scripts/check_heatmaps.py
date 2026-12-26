"""Do the heat maps point at the actual defects? Checked against the datasets' hand-drawn defect outlines.

For every product, held-out photos (never used for training) are run through the same code the app uses,
and the marks the app draws (outlined regions + yellow boxes) are compared with the true defect area:

  peak on defect   the hottest spot of the heat map lies on the defect
  marked defect    a drawn mark overlaps the defect
  flagged, no mark the image was judged defective but nothing was drawn (user would see no location)
  good marked      a good photo still got a drawn mark
  mark precision   share of the marked area that is really defect
  pixel AUROC      how well heat separates defect pixels from normal ones (1.0 = perfect)

    python scripts/check_heatmaps.py [product ...]      -> docs/results/heatmap_check.md
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from _common import ROOT, categories, label_of, splits

from anomaly_vision.heatmap import defect_mask  # noqa: E402
from app.vision.engine import get_engine, marked_map  # noqa: E402

MAX_DEFECT, MAX_GOOD = 20, 10


def gt_mask(img_path, shape):
    gt_dir = img_path.parents[2] / "ground_truth" / label_of(img_path)
    for name in (f"{img_path.stem}_mask.png", f"{img_path.stem}.png"):
        p = gt_dir / name
        if p.is_file():
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 127
    return None


def small(a, side=160):
    h, w = a.shape[:2]
    s = side / max(h, w)
    return cv2.resize(a.astype(np.float32), (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def check(eng, cat):
    sp = splits(cat)
    defects = [p for p in sp["classifier_holdout"] if label_of(p) != "good"][:MAX_DEFECT]
    goods = sp["good_holdout"][:MAX_GOOD]
    r = dict(n=0, peak=0, marked=0, flagged=0, flag_nomark=0, prec=[], good_n=0, good_marked=0, good_flagged=0)
    px_s, px_y = [], []
    for p in defects:
        img = cv2.imread(str(p))
        if img is None:
            continue
        gt = gt_mask(p, img.shape)
        if gt is None or not gt.any():
            continue
        a = eng.analyze(img, cat)
        flagged = a["score01"] >= 0.5
        m, regions = marked_map(a["map01"], flagged)  # exactly what the app draws
        tol = max(3, int(0.01 * max(m.shape)))  # outlines are hand-drawn: allow ~1% of the image
        near = cv2.dilate(gt.astype(np.uint8), np.ones((2 * tol + 1,) * 2, np.uint8)).astype(bool)
        marks = defect_mask(m).astype(bool) if flagged else np.zeros(m.shape, bool)
        for reg in regions:  # the yellow boxes count as marks too
            x, y, bw, bh = reg["bbox"]
            box = np.zeros_like(marks)
            box[y:y + bh, x:x + bw] = True
            marks |= box & (m >= 0.5 * m.max())
        r["n"] += 1
        r["peak"] += bool(near[np.unravel_index(np.argmax(m), m.shape)])
        r["marked"] += bool((marks & near).any())
        r["flagged"] += flagged
        r["flag_nomark"] += flagged and not regions
        if marks.any():
            r["prec"].append(float((marks & near).sum() / marks.sum()))
        px_s.append(small(m).ravel())
        px_y.append(small(gt.astype(np.float32)).ravel() > 0.5)
    for p in goods:
        img = cv2.imread(str(p))
        if img is None:
            continue
        a = eng.analyze(img, cat)
        r["good_n"] += 1
        flagged = a["score01"] >= 0.5
        r["good_flagged"] += flagged
        r["good_marked"] += bool(marked_map(a["map01"], flagged)[1])
    y = np.concatenate(px_y) if px_y else np.array([])
    r["pixel_auroc"] = float(roc_auc_score(y, np.concatenate(px_s))) if y.size and 0 < y.sum() < y.size else None
    return r


def pct(a, b):
    return f"{a}/{b} ({a / b:.0%})" if b else "-"


def main(cats):
    eng = get_engine()
    rows, tot = [], dict(n=0, peak=0, marked=0, flagged=0, flag_nomark=0, good_n=0, good_marked=0, good_flagged=0)
    for c in cats:
        t = time.time()
        r = check(eng, c)
        for k in tot:
            tot[k] += r[k]
        prec = f"{np.mean(r['prec']):.0%}" if r["prec"] else "-"
        au = f"{r['pixel_auroc']:.3f}" if r["pixel_auroc"] is not None else "-"
        row = (f"| {c} | {pct(r['peak'], r['n'])} | {pct(r['marked'], r['n'])} | {pct(r['flag_nomark'], r['flagged'])} "
               f"| {pct(r['good_marked'], r['good_n'])} | {prec} | {au} |")
        rows.append(row)
        print(row, f"{time.time() - t:.0f}s", flush=True)
    head = ("| Product | Peak on defect | Marked defect | Flagged, no mark | Good marked | Mark precision | Pixel AUROC |\n"
            "|---|---|---|---|---|---|---|")
    total = (f"| **all** | **{pct(tot['peak'], tot['n'])}** | **{pct(tot['marked'], tot['n'])}** "
             f"| **{pct(tot['flag_nomark'], tot['flagged'])}** | **{pct(tot['good_marked'], tot['good_n'])}** | | |")
    md = ["# Heat map check against the true defect outlines", "",
          "Held-out photos only; marks = what the app draws (outlines and yellow boxes). See scripts/check_heatmaps.py.",
          "", head, *rows, total, ""]
    if len(cats) == len(categories()):
        (ROOT / "docs" / "results" / "heatmap_check.md").write_text("\n".join(md), encoding="utf-8")
    print(total)


if __name__ == "__main__":
    main(sys.argv[1:] or categories())
