"""End-to-end test of the six-agent workflow on HELD-OUT MVTec images
(never used for training, threshold tuning or the seeded history).

Checks per category: product auto-detection, defect / normal decision,
defect-type classification, and that every agent ran. Results are printed
and written to docs/test_results.md. Nothing is stored in the database.

    python scripts/test_pipeline.py                # 3 images per defect type, 3 normal
    python scripts/test_pipeline.py --per-type 100 # every held-out image
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict

import cv2

from _common import ROOT, settings, categories, info_of, label_of, splits

from app.agents.graph import run_workflow  # noqa: E402
from app.core.database import init_db  # noqa: E402
from app.vision.engine import get_engine  # noqa: E402
from app.vision.vector_store import store  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=3)
    ap.add_argument("--good", type=int, default=3)
    ap.add_argument("--category", nargs="*")
    args = ap.parse_args()
    init_db()
    store.rebuild()
    eng = get_engine()
    print("Loading models on", eng.device)
    eng.warmup()

    stats = defaultdict(lambda: defaultdict(int))
    dsname: dict[str, str] = {}
    examples, times = [], []
    for cat in args.category or categories():
        info = info_of(cat)
        if info.get("user_added"):
            continue
        s = splits(cat)
        classes = set(info.get("classes", []))
        dsname[cat] = info.get("dataset", "MVTec AD")
        per: dict[str, list] = defaultdict(list)
        for p in s["classifier_holdout"]:
            if len(per[label_of(p)]) < args.per_type:
                per[label_of(p)].append(p)
        items = [(p, "good") for p in s["good_holdout"][:args.good]] + [(p, l) for l, ps in per.items() for p in ps]
        for path, truth in items:
            t = time.perf_counter()
            st = run_workflow({"image_bgr": cv2.imread(str(path)), "filename": path.name,
                               "requested_category": "auto", "metadata": {}, "media_stem": f"test_{cat}_{truth}_{path.stem}"})
            times.append((time.perf_counter() - t) * 1000)
            det, cls = st["detection"], st.get("classification") or {}
            c = stats[cat]
            c["n"] += 1
            c["cat_ok"] += det["category"] == cat
            is_def = truth != "good"
            c["good" if not is_def else "defect"] += 1
            c["tn" if not is_def and not det["is_anomalous"] else "tp" if is_def and det["is_anomalous"] else "x"] += 1
            if is_def and det["is_anomalous"] and truth in classes:
                c["cls_n"] += 1
                c["cls_ok"] += cls.get("defect_type") == truth
            c["agents_ok"] += all(tr["status"] in ("completed", "skipped") for tr in st["trace"]) and len(st["trace"]) == 6
            if len(examples) < 400:
                examples.append((cat, path.name, truth, det["anomaly_score"], det["is_anomalous"], cls.get("defect_type"),
                                 (st.get("root_cause") or {}).get("top_cause"), st["report"]["overall_confidence"]))

    lines = ["# End-to-end test on held-out images", "",
             "Held-out = never used for training, threshold tuning or the seeded history. Product auto-detect picks among "
             f"all {len(categories())} trained products.", "", "## By dataset", "",
             "| Dataset | Products | Images | Product auto-detect | Normal correctly passed | Defects detected | Defect type correct | All 6 agents OK |",
             "|---|---|---|---|---|---|---|---|"]
    by_ds: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    for cat, c in stats.items():
        for k, v in c.items():
            by_ds[dsname[cat]][k] += v
        by_ds[dsname[cat]]["products"] += 1
    r = lambda a, b: f"{a}/{b} ({a / max(1, b):.0%})"  # noqa: E731
    for ds, c in by_ds.items():
        lines.append(f"| {ds} | {c['products']} | {c['n']} | {r(c['cat_ok'], c['n'])} | {r(c['tn'], c['good'])} | "
                     f"{r(c['tp'], c['defect'])} | {r(c['cls_ok'], c['cls_n'])} | {c['agents_ok']}/{c['n']} |")
    lines += ["", "## By product", "",
             "| Category | Images | Product auto-detect | Normal correctly passed | Defects detected | Defect type correct | All 6 agents OK |",
             "|---|---|---|---|---|---|---|"]
    tot = defaultdict(int)
    for cat, c in stats.items():
        for k, v in c.items():
            tot[k] += v
        cls = f"{c['cls_ok']}/{c['cls_n']}" if c["cls_n"] else "-"
        lines.append(f"| {cat} | {c['n']} | {c['cat_ok']}/{c['n']} | {c['tn']}/{c['good']} | {c['tp']}/{c['defect']} | {cls} | {c['agents_ok']}/{c['n']} |")
    lines.append(f"| **total** | {tot['n']} | {tot['cat_ok']}/{tot['n']} ({tot['cat_ok'] / tot['n']:.0%}) | "
                 f"{tot['tn']}/{tot['good']} ({tot['tn'] / max(1, tot['good']):.0%}) | {tot['tp']}/{tot['defect']} ({tot['tp'] / max(1, tot['defect']):.0%}) | "
                 f"{tot['cls_ok']}/{tot['cls_n']} ({tot['cls_ok'] / max(1, tot['cls_n']):.0%}) | {tot['agents_ok']}/{tot['n']} |")
    times_sorted = sorted(times)
    lines += ["", f"Mean time per image (all six agents, {get_engine().device}): {sum(times) / len(times):.0f} ms "
              f"(median {times_sorted[len(times) // 2]:.0f} ms).", "",
              "## Per-image results", "", "| Category | Image | Truth | Score | Verdict | Predicted type | Top root cause | Confidence |",
              "|---|---|---|---|---|---|---|---|"]
    for cat, name, truth, score, anom, dt, rc, conf in examples:
        lines.append(f"| {cat} | {name} | {truth} | {score:.2f} | {'DEFECT' if anom else 'pass'} | {dt or '-'} | {rc or '-'} | {conf:.0%} |")
    out = ROOT / "docs" / "results" / "test_results.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:len(stats) + len(by_ds) + 14]))
    print(f"\nFull results: {out}")
    for f in settings.media_dir.glob("test_*"):  # heatmaps written while testing (no inspection uses them)
        f.unlink()


if __name__ == "__main__":
    main()
