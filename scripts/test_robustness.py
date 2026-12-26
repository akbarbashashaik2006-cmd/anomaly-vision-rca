"""Robustness test: does the six-agent workflow still work on images that look
like real shop-floor photos rather than clean dataset scans?

For held-out MVTec images (never used for training) it applies realistic
changes - JPEG compression, lighting, slight blur, lower resolution, an
off-centre phone-style crop - and checks product recognition and the
defect / normal verdict. It also feeds unrelated photos (no product at all)
to check that the product recogniser rejects them instead of guessing.

Writes docs/robustness_results.md. Nothing is stored in the database.

    python scripts/test_robustness.py
    python scripts/test_robustness.py --ood-dir C:\\path\\to\\other\\photos
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from _common import ROOT, settings, categories, label_of, splits

from app.agents.graph import run_workflow  # noqa: E402
from app.core.database import init_db  # noqa: E402
from app.vision.engine import IMG_EXT, get_engine  # noqa: E402
from app.vision.vector_store import store  # noqa: E402


def jpeg(img, q=55):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


VARIANTS = {
    "original": lambda im: im,
    "jpeg q55": jpeg,
    "brighter +20%": lambda im: cv2.convertScaleAbs(im, alpha=1.2, beta=0),
    "darker -20%": lambda im: cv2.convertScaleAbs(im, alpha=0.8, beta=0),
    "slight blur": lambda im: cv2.GaussianBlur(im, (3, 3), 0),
    "half resolution": lambda im: cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
    "phone crop + jpeg": lambda im: jpeg(im[int(im.shape[0] * .03):int(im.shape[0] * .97),
                                           int(im.shape[1] * .05):int(im.shape[1] * .99)], 70),
}


def synthetic_ood() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    g = np.tile(np.linspace(0, 255, 512, dtype=np.uint8), (512, 1))
    return [("random noise", rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)),
            ("grey gradient", cv2.merge([g, g, g])),
            ("blank white", np.full((512, 512, 3), 255, np.uint8))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=2, help="good and defect images per product")
    ap.add_argument("--ood-dir", default=r"C:\Windows\Web", help="folder of unrelated photos")
    args = ap.parse_args()
    init_db()
    store.rebuild()
    eng = get_engine()
    eng.warmup()

    stats = defaultdict(lambda: defaultdict(int))
    rows, times = [], []
    for cat in categories():
        s = splits(cat)
        items = [(p, "good") for p in s["good_holdout"][:args.per_class]]
        items += [(p, label_of(p)) for p in s["classifier_holdout"][:: max(1, len(s["classifier_holdout"]) // args.per_class)][:args.per_class]]
        for path, truth in items:
            base = cv2.imread(str(path))
            for vname, fn in VARIANTS.items():
                img = fn(base)
                t = time.perf_counter()
                st = run_workflow({"image_bgr": img, "filename": path.name, "requested_category": "auto",
                                   "metadata": {}, "media_stem": f"robust_{cat}_{vname[:5]}_{path.stem}"})
                times.append((time.perf_counter() - t) * 1000)
                det = st["detection"]
                if "error" in det:
                    ok_cat, ok_verdict = False, False
                else:
                    ok_cat = det["category"] == cat
                    ok_verdict = det["is_anomalous"] == (truth != "good")
                c = stats[vname]
                c["n"] += 1
                c["cat"] += ok_cat
                c["verdict"] += ok_verdict
                c["both"] += ok_cat and ok_verdict
                rows.append((cat, path.name, truth, vname, det.get("category", "rejected"),
                             det.get("anomaly_score"), det.get("is_anomalous")))

    # unrelated photos: the recogniser should say "not a trained product" (they then go to zero-shot mode)
    ood = synthetic_ood()
    d = Path(args.ood_dir)
    if d.exists():
        for p in sorted(x for x in d.rglob("*") if x.suffix.lower() in IMG_EXT)[:12]:
            im = cv2.imread(str(p))
            if im is not None:
                ood.append((p.name, im))
    ood_rows = []
    for name, im in ood:
        cat, conf, _, sim = eng.recognise(im[..., ::-1].copy(), with_similarity=True)
        ood_rows.append((name, cat, sim, sim < eng.min_similarity))

    lines = ["# Robustness test: realistic photo conditions + unrelated images", "",
             f"Held-out test images, {args.per_class} normal + {args.per_class} defective per product, "
             f"{len(categories())} products, each under {len(VARIANTS)} conditions. Product is auto-detected.", "",
             "| Condition | Images | Product recognised | Verdict correct (defect / normal) | Both correct |", "|---|---|---|---|---|"]
    tot = defaultdict(int)
    for vname in VARIANTS:
        c = stats[vname]
        for k, v in c.items():
            tot[k] += v
        lines.append(f"| {vname} | {c['n']} | {c['cat']}/{c['n']} ({c['cat'] / c['n']:.0%}) | "
                     f"{c['verdict']}/{c['n']} ({c['verdict'] / c['n']:.0%}) | {c['both'] / c['n']:.0%} |")
    lines.append(f"| **all** | {tot['n']} | {tot['cat'] / tot['n']:.0%} | {tot['verdict'] / tot['n']:.0%} | {tot['both'] / tot['n']:.0%} |")
    lines += ["", f"Mean time per image (all six agents, {eng.device}): {np.mean(times):.0f} ms.", "",
              f"## Unrelated images (should be recognised as NOT a trained product and sent to zero-shot mode, similarity < {eng.min_similarity:.3f})", "",
              "| Image | Closest product | Similarity | Sent to zero-shot |", "|---|---|---|---|"]
    lines += [f"| {n} | {c} | {s:.3f} | {'yes' if r else 'NO'} |" for n, c, s, r in ood_rows]
    rej = sum(r for *_, r in ood_rows)
    lines += ["", f"{rej}/{len(ood_rows)} unrelated images correctly treated as not a trained product.", "", "## Failures", "",
              "| Product | Image | Truth | Condition | Recognised as | Score | Verdict |", "|---|---|---|---|---|---|---|"]
    for cat, name, truth, vname, got, score, anom in rows:
        if got != cat or anom != (truth != "good"):
            lines.append(f"| {cat} | {name} | {truth} | {vname} | {got} | {score if score is None else f'{score:.2f}'} | "
                         f"{'-' if anom is None else 'DEFECT' if anom else 'pass'} |")
    out = ROOT / "docs" / "results" / "robustness_results.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:len(VARIANTS) + 12 + len(ood_rows) + 4]))
    print(f"\nFull results: {out}")
    for f in settings.media_dir.glob("robust_*"):  # heatmaps written while testing (no inspection uses them)
        f.unlink()


if __name__ == "__main__":
    main()
