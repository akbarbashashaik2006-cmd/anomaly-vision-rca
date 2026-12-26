"""Measure the zero-shot (any-part) mode honestly.

    python scripts/eval_zero_shot.py [--n 15]

The decision threshold (models/zeroshot.json) is chosen on MVTec AD only. It is then
measured, unchanged, on VisA, MPDD and BTAD - products the zero-shot settings never saw -
so those numbers show what to expect on a new part. Writes docs/zero_shot_results.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.vision.zeroshot import CALIB, get_zeroshot  # noqa: E402
from app.agents.knowledge import family_of  # noqa: E402

DS = ROOT / "datasets"
SETS = [("MVTec AD", DS / "mvtec_ad", "threshold chosen here"), ("VisA", DS / "visa", "unseen"),
        ("MPDD", DS / "mpdd", "unseen, metal parts"), ("BTAD", DS / "btad", "unseen")]
ZS_FAMILY = {"crack": "crack", "broken": "fracture", "rust": "corrosion", "scratch": "scratch", "dent": "deformation",
             "contamination": "contamination", "hole": "puncture", "missing_part": "assembly_error"}


def sample(root: Path, n: int, rng: random.Random):
    out = []
    for cat in sorted(p.name for p in root.iterdir() if (p / "test" / "good").exists()):
        good = sorted((root / cat / "test" / "good").glob("*"))
        bad = sorted(p for d in (root / cat / "test").iterdir() if d.name != "good" for p in d.glob("*"))
        out += [(cat, p, 0) for p in rng.sample(good, min(n, len(good)))]
        out += [(cat, p, 1) for p in rng.sample(bad, min(n, len(bad)))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15, help="good and defective images per product")
    args = ap.parse_args()
    zs = get_zeroshot()
    results, rows_all = [], {}
    for name, root, note in SETS:
        if not root.exists():
            continue
        rows = []
        for cat, p, y in sample(root, args.n, random.Random(0)):
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            obj, _ = zs.guess_object(rgb)
            r = zs.analyze(rgb, obj)
            rows.append({"cat": cat, "y": y, "type": p.parent.name, "raw": r["raw_score"], "obj": obj,
                         "zs_type": next(iter(r["defect_types"]))})
        rows_all[name] = rows
        print(name, len(rows), flush=True)

    # threshold: Youden point on MVTec only
    mv = rows_all["MVTec AD"]
    fpr, tpr, th = roc_curve([r["y"] for r in mv], [r["raw"] for r in mv])
    t = float(th[np.argmax(tpr - fpr)])
    s = float(np.std([r["raw"] for r in mv]) / 4)
    CALIB.parent.mkdir(parents=True, exist_ok=True)
    CALIB.write_text(json.dumps({"t": round(t, 4), "s": round(s, 4), "t_pix": round(t, 4), "s_pix": round(s, 4),
                                 "chosen_on": "MVTec AD sample (Youden)"}, indent=2))
    for name, rows in rows_all.items():
        y = np.array([r["y"] for r in rows]); raw = np.array([r["raw"] for r in rows]); pred = raw >= t
        cats = sorted({r["cat"] for r in rows})
        per = [roc_auc_score(y[[r["cat"] == c for r in rows]], raw[[r["cat"] == c for r in rows]]) for c in cats]
        # defect family agreement where the dataset's defect name maps to a known family
        fam = [(family_of(r["type"]), ZS_FAMILY.get(r["zs_type"])) for r in rows
               if r["y"] and family_of(r["type"]) in ZS_FAMILY.values()]
        results.append({"name": name, "note": next(n for nm, _, n in SETS if nm == name), "n": len(rows),
                        "products": len(cats), "auroc": float(roc_auc_score(y, raw)), "auroc_per_product": float(np.mean(per)),
                        "accuracy": float((pred == y).mean()), "recall": float(pred[y == 1].mean()),
                        "false_alarm_rate": float(pred[y == 0].mean()),
                        "defect_family_accuracy": float(np.mean([a == b for a, b in fam])) if fam else None,
                        "defect_family_n": len(fam)})
    unseen = [r for r in results if r["name"] != "MVTec AD"]
    out = {"threshold": t, "sets": results,
           "summary": (f"On unseen products (VisA/MPDD/BTAD, {sum(r['n'] for r in unseen)} images) the zero-shot mode reaches "
                       f"{np.mean([r['accuracy'] for r in unseen]):.0%} accuracy, catching {np.mean([r['recall'] for r in unseen]):.0%} "
                       f"of defects with {np.mean([r['false_alarm_rate'] for r in unseen]):.0%} false alarms - versus "
                       "about 80-95% of defects caught by a trained product. Use it to screen, and add the product for reliable results.") if unseen else ""}
    (ROOT / "docs" / "results" / "zero_shot_results.json").write_text(json.dumps(out, indent=2))
    md = ["# Zero-shot (any-part) mode - measured accuracy", "",
          "CLIP ViT-B/16 (OpenAI weights), WinCLIP-style windows + text prompts. No training photos of the product.",
          f"Decision threshold {t:.3f}, chosen on the MVTec AD sample only; VisA, MPDD and BTAD are unseen.", "",
          "| Test set | Products | Images | AUROC (one threshold) | Mean AUROC per product | Accuracy | Recall | False alarms | Defect family match |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        fa = "-" if r["defect_family_accuracy"] is None else f"{r['defect_family_accuracy']:.0%} (n={r['defect_family_n']})"
        md.append(f"| {r['name']} ({r['note']}) | {r['products']} | {r['n']} | {r['auroc']:.3f} | {r['auroc_per_product']:.3f} | "
                  f"{r['accuracy']:.1%} | {r['recall']:.1%} | {r['false_alarm_rate']:.1%} | {fa} |")
    md += ["", out["summary"], ""]
    (ROOT / "docs" / "results" / "zero_shot_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
