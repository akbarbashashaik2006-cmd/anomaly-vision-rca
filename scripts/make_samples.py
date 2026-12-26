"""Sample images for trying the system yourself + the trained-products inventory files.

    python scripts/make_samples.py

* docs/sample_images/<dataset>/<product>/ : 2 good + 2 defective HELD-OUT test photos per product
  (never used in training), named good_1.jpg, defect_<type>_1.jpg, ...
* docs/sample_images/contact_sheet_<dataset>.png : labelled overview of those photos.
* sample_images/ : 1 good + 2 defective per new product for the Inspect page's sample picker.
* docs/trained_products.md / .csv : what every model was trained and tested on, with accuracy.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.agents.knowledge import PRODUCTS  # noqa: E402
from app.core.paths import model_dirs, resolve_data_path  # noqa: E402
from app.products import inventory, load_user_products, totals  # noqa: E402

MODELS, OUT, DEMO = ROOT / "models", ROOT / "docs" / "sample_images", ROOT / "sample_images"
TILE = 220


def resolve(p: str) -> Path:
    return resolve_data_path(p)


def pick(info: dict):
    goods = [resolve(p) for p in info.get("good_holdout", [])][:2]
    by_type: dict[str, list] = {}
    for p in info.get("classifier_holdout", []):
        by_type.setdefault(Path(p.replace("\\", "/")).parent.name, []).append(resolve(p))
    bads, types = [], sorted(by_type, key=lambda t: -len(by_type[t]))
    for i in range(2):  # two different defect types when there are
        t = types[i % len(types)] if types else None
        if t and by_type[t]:
            bads.append((t, by_type[t].pop(0)))
    return goods, bads


def tile(img, text, good):
    h, w = img.shape[:2]
    s = TILE / max(h, w)
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.full((TILE + 26, TILE, 3), 24, np.uint8)
    y0, x0 = (TILE - img.shape[0]) // 2, (TILE - img.shape[1]) // 2
    canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    col = (60, 170, 20) if good else (60, 60, 220)
    cv2.rectangle(canvas, (0, TILE), (TILE, TILE + 26), col, -1)
    cv2.putText(canvas, text[:30], (6, TILE + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    load_user_products()
    if OUT.exists():
        shutil.rmtree(OUT)
    sheets: dict[str, list] = {}
    for d in model_dirs().values():
        ip = d / "train_info.json"
        if not ip.exists() or not (d / "patchcore.json").exists():
            continue
        info = json.loads(ip.read_text())
        ds = info.get("dataset", "MVTec AD")
        goods, bads = pick(info)
        dst = OUT / ds.replace(" ", "_") / d.name
        dst.mkdir(parents=True, exist_ok=True)
        label = PRODUCTS.get(d.name, {}).get("label", d.name)
        row = []
        for i, p in enumerate(goods, 1):
            img = cv2.imread(str(p))
            cv2.imwrite(str(dst / f"good_{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            row.append(tile(img, f"GOOD", True))
        for i, (t, p) in enumerate(bads, 1):
            img = cv2.imread(str(p))
            cv2.imwrite(str(dst / f"defect_{t}_{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            row.append(tile(img, f"DEFECT: {t.replace('_', ' ')}", False))
        sheets.setdefault(ds, []).append((label, row))
        # Inspect-page samples for the new products (MVTec ones already exist)
        if ds != "MVTec AD" and not info.get("user_added"):
            for old in DEMO.glob(f"{d.name}__*"):
                old.unlink()
            if goods:
                shutil.copy(goods[0], DEMO / f"{d.name}__good__{goods[0].stem}{goods[0].suffix}")
            for t, p in bads:
                shutil.copy(p, DEMO / f"{d.name}__{t}__{p.stem}{p.suffix}")

    for ds, items in sheets.items():
        rows = []
        for label, tiles in items:
            while len(tiles) < 4:
                tiles.append(np.full((TILE + 26, TILE, 3), 24, np.uint8))
            head = np.full((TILE + 26, 250, 3), 32, np.uint8)
            for k, line in enumerate(_wrap(label, 22)[:4]):
                cv2.putText(head, line, (10, 40 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
            rows.append(np.hstack([head] + [np.pad(t, ((0, 0), (4, 0), (0, 0))) for t in tiles[:4]]))
            rows.append(np.full((6, rows[-1].shape[1], 3), 16, np.uint8))
        title = np.full((50, rows[0].shape[1], 3), 16, np.uint8)
        cv2.putText(title, f"{ds} - held-out test photos (2 good, 2 defective per product)", (12, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(OUT / f"contact_sheet_{ds.replace(' ', '_')}.png"), np.vstack([title] + rows))
        print("sheet", ds, len(items))

    rows = inventory()
    t = totals(rows)
    cols = ["label", "name", "dataset", "license", "user_added", "train_normal", "test_normal", "test_defective", "defect_types",
            "image_auroc", "pixel_auroc", "accuracy", "recall", "false_alarm_rate", "defect_type_accuracy"]
    with open(ROOT / "docs" / "results" / "trained_products.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([" ".join(f"{k}:{n}" for k, n in r[c].items()) if c == "defect_types" else
                        (round(r[c], 4) if isinstance(r[c], float) else r[c]) for c in cols])
    f2 = lambda v: "-" if v is None else f"{v:.1%}"  # noqa: E731
    md = ["# Trained products", "",
          f"**{t['all']['products']} products** (before: 15, MVTec AD only) - "
          f"{t['all']['train_normal']:,} normal training photos, {t['all']['test_normal']:,} good + "
          f"{t['all']['test_defective']:,} defective test photos.", "",
          "| Dataset | Products | Train normal | Test good | Test defective |", "|---|---|---|---|---|"]
    for ds, v in t["by_dataset"].items():
        md.append(f"| {ds} | {v['products']} | {v['train_normal']:,} | {v['test_normal']:,} | {v['test_defective']:,} |")
    md += ["", "Accuracy / recall / false alarms: at the decision threshold, on held-out test photos never used for training "
           "or tuning. AUROCs: full test set. Sample photos: `docs/sample_images/`.", "",
           "| Product | Dataset | Train normal | Test good | Test defective | Defect types (count) | Image AUROC | Pixel AUROC | Accuracy | Recall | False alarms | Defect-type acc. |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        dt = ", ".join(f"{k.replace('_', ' ')} ({n})" for k, n in r["defect_types"].items()) or "-"
        md.append(f"| {r['label']} (`{r['name']}`) | {r['dataset']} | {r['train_normal']} | {r['test_normal']} | {r['test_defective']} | {dt} | "
                  f"{f2(r['image_auroc'])} | {f2(r['pixel_auroc'])} | {f2(r['accuracy'])} | {f2(r['recall'])} | {f2(r['false_alarm_rate'])} | {f2(r['defect_type_accuracy'])} |")
    md += ["", "Licences: MVTec AD CC BY-NC-SA 4.0 · VisA CC BY 4.0 · MPDD CC BY-NC-SA 4.0 · BTAD CC BY-SA 4.0 "
           "(non-commercial use for MVTec AD and MPDD).", ""]
    (ROOT / "docs" / "results" / "trained_products.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(t["all"]))


def _wrap(s, n):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + [cur] if cur else lines


if __name__ == "__main__":
    main()
