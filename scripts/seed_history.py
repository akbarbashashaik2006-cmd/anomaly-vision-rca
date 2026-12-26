"""Build the historical defect database + FAISS index.

Runs the full six-agent workflow on the labelled defect images of each
category's classifier-TRAINING split (never the hold-out split used for the
demo samples and tests) and on a few normal images, and stores them as past
inspections spread over the last 30 days. Process metadata (machine, shift,
temperature, humidity, hours since maintenance) is SIMULATED for the demo and
is clearly marked as source="seed" in the database.

    python scripts/seed_history.py            # add history (skips if already seeded)
    python scripts/seed_history.py --reset    # wipe the database and media first
"""
from __future__ import annotations

import argparse
import random
import shutil
import time
from datetime import timedelta

import cv2
from sqlalchemy import func, select

from _common import categories, label_of, settings, splits

from app.core.database import Base, Inspection, SessionLocal, engine, init_db, utcnow  # noqa: E402
from app.services import analyze_image  # noqa: E402
from app.vision.engine import get_engine  # noqa: E402
from app.vision.vector_store import store  # noqa: E402

MACHINES = {c: [f"{c[:3].upper()}-{i:02d}" for i in (1, 2, 3)] for c in categories()}


def fake_metadata(rng: random.Random, cat: str, label: str | None) -> dict:
    machines = MACHINES[cat]
    # One machine per category is the "problem machine": more hours since service.
    m = rng.choices(machines, weights=[0.5, 0.3, 0.2])[0] if label else rng.choice(machines)
    hours = rng.uniform(380, 700) if (m == machines[0] and label) else rng.uniform(20, 380)
    hum = rng.uniform(40, 62)
    if label in ("contamination", "metal_contamination", "oil", "liquid", "color", "glue"):
        hum = rng.uniform(55, 80)
    return {"machine_id": m, "production_line": f"Line {machines.index(m) + 1}",
            "shift": rng.choice(["morning", "afternoon", "night"]),
            "temperature_c": round(rng.uniform(20, 38), 1), "humidity_pct": round(hum, 1),
            "hours_since_maintenance": round(hours), "operator": rng.choice(["OP-101", "OP-114", "OP-127", "OP-133"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--per-type", type=int, default=6, help="defect images per defect type")
    ap.add_argument("--good", type=int, default=4, help="normal images per category")
    args = ap.parse_args()

    if args.reset:
        Base.metadata.drop_all(engine)
        shutil.rmtree(settings.media_dir, ignore_errors=True)
        shutil.rmtree(settings.reports_dir, ignore_errors=True)
        settings.ensure_dirs()
    init_db()
    with SessionLocal() as db:
        if db.scalar(select(func.count()).select_from(Inspection).where(Inspection.source == "seed")):
            print("History already seeded - use --reset to rebuild.")
            return
    store.rebuild()

    rng = random.Random(7)
    eng = get_engine()
    t0 = time.time()
    jobs = []
    for cat in categories():
        s = splits(cat)
        by_type: dict[str, list] = {}
        for p in s["classifier_train"]:
            by_type.setdefault(label_of(p), []).append(p)
        for lab, ps in by_type.items():
            jobs += [(cat, p, lab) for p in ps[:args.per_type]]
        train_good = sorted((settings.dataset_dir / cat / "train" / "good").glob("*.png"))[-args.good:]
        jobs += [(cat, p, None) for p in train_good]
    rng.shuffle(jobs)
    # Oldest first so recurrence counts build up like real history.
    stamps = sorted(utcnow() - timedelta(days=rng.uniform(0.5, 30)) for _ in jobs)

    for n, ((cat, path, lab), ts) in enumerate(zip(jobs, stamps), 1):
        eng.model(cat)
        img = cv2.imread(str(path))
        res = analyze_image(img, f"{cat}/{path.parent.name}/{path.name}", category=cat,
                            metadata=fake_metadata(rng, cat, lab), source="seed",
                            known_label=lab, created_at=ts)
        if n % 25 == 0 or n == len(jobs):
            print(f"  {n}/{len(jobs)}  {time.time() - t0:.0f}s  last: {cat}/{lab or 'good'} -> "
                  f"{'DEFECT' if res['is_anomalous'] else 'normal'} {res['anomaly_score']:.2f}")
    with SessionLocal() as db:
        total = db.scalar(select(func.count()).select_from(Inspection))
    print(f"Seeded {len(jobs)} historical inspections in {time.time() - t0:.0f}s (database total {total}).")


if __name__ == "__main__":
    main()
