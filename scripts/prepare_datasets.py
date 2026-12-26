"""Convert the extra public datasets to the MVTec AD folder layout the trainer reads.

    python scripts/prepare_datasets.py visa  <visa_raw>  <out>   # VisA (Amazon, CC BY 4.0)
    python scripts/prepare_datasets.py mpdd  <mpdd_raw>  <out>   # MPDD (CC BY-NC-SA 4.0) - already MVTec layout, copied
    python scripts/prepare_datasets.py btad  <btad_raw>  <out>   # BTAD (CC BY-SA 4.0) - already MVTec-like, masks renamed

VisA: the official 1-class split (split_csv/1cls.csv) gives train/test; the per-image
defect names come from <object>/image_anno.csv ("bent", "scratch", ...; several names
on one image -> "combined"). Images are downscaled to max 768 px (the model works at
256 px) to keep the copy small.
"""
from __future__ import annotations

import csv
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

MAX_SIDE = 768


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "defective"


def _save(src: Path, dst: Path, mask: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {src}")
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA)
    if mask:
        img = ((img > 0) * 255).astype(np.uint8)
        cv2.imwrite(str(dst), img)
    else:
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def visa(raw: Path, out: Path) -> None:
    types: dict[str, str] = {}
    for anno in raw.glob("*/image_anno.csv"):
        with open(anno, newline="") as f:
            for row in csv.DictReader(f):
                lab = row["label"].strip()
                if lab and lab != "normal":
                    names = [_slug(x) for x in re.split(r"[,;]", lab) if x.strip()]
                    types[row["image"]] = names[0] if len(set(names)) == 1 else "combined"
    with open(raw / "split_csv" / "1cls.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    n = 0
    for r in rows:
        obj, split, label, img = r["object"], r["split"], r["label"], r["image"]
        stem = Path(img).stem
        if label == "normal":
            _save(raw / img, out / obj / split / "good" / f"{stem}.jpg")
        else:
            t = types.get(img, "defective")
            _save(raw / img, out / obj / "test" / t / f"{stem}.jpg")
            if r["mask"]:
                _save(raw / r["mask"], out / obj / "ground_truth" / t / f"{stem}_mask.png", mask=True)
        n += 1
        if n % 1000 == 0:
            print(n, "/", len(rows), flush=True)
    print("VisA:", n, "images")


def mpdd(raw: Path, out: Path) -> None:
    src = raw / "MPDD" if (raw / "MPDD").exists() else raw
    for cat in sorted(p for p in src.iterdir() if (p / "train" / "good").exists()):
        for p in cat.rglob("*"):
            if p.is_file():
                _save(p, out / cat.name / p.relative_to(cat).with_suffix(".png" if "ground_truth" in p.parts else ".jpg"),
                      mask="ground_truth" in p.parts)
        print("MPDD:", cat.name, flush=True)


def btad(raw: Path, out: Path) -> None:
    src = next((p for p in [raw / "BTech_Dataset_transformed", raw] if p.exists() and any(p.glob("*/train/ok"))), raw)
    for cat in sorted(p for p in src.iterdir() if (p / "train" / "ok").exists()):
        for p in (cat / "train" / "ok").glob("*"):
            _save(p, out / cat.name / "train" / "good" / f"{p.stem}.jpg")
        for p in (cat / "test" / "ok").glob("*"):
            _save(p, out / cat.name / "test" / "good" / f"{p.stem}.jpg")
        for p in (cat / "test" / "ko").glob("*"):
            _save(p, out / cat.name / "test" / "defective" / f"{p.stem}.jpg")
        for p in (cat / "ground_truth" / "ko").glob("*"):
            _save(p, out / cat.name / "ground_truth" / "defective" / f"{p.stem}_mask.png", mask=True)
        print("BTAD:", cat.name, flush=True)


if __name__ == "__main__":
    kind, raw, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    {"visa": visa, "mpdd": mpdd, "btad": btad}[kind](raw, out)
