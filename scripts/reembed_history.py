"""After retraining a product, recompute the similarity fingerprints of its stored inspections.

Each inspection keeps a 64-d embedding made by the product's model at the time (used by the Similarity &
Retrieval agent). A retrained model embeds images differently, so old and new fingerprints would no longer be
comparable. This re-runs each stored image (data/media/<id>_orig.jpg) through the current model and updates
only the embedding - the recorded verdict, defect type and root cause stay as they were.

    python scripts/reembed_history.py visa_capsules visa_pcb1 ...
Restart the app afterwards (it rebuilds its search index from the database at start-up).
"""
from __future__ import annotations

import sys

import cv2
import numpy as np
from sqlalchemy import select

from _common import settings  # noqa: F401  (puts backend/ on the path)

from app.core.database import Inspection, SessionLocal, init_db  # noqa: E402
from app.vision.engine import get_engine  # noqa: E402


def main(categories: list[str]) -> None:
    init_db()
    eng = get_engine()
    for cat in categories:
        if cat not in eng.categories:
            print(f"[{cat}] not a trained product - skipped")
            continue
        done = missing = 0
        with SessionLocal() as db:
            rows = db.scalars(select(Inspection).where(Inspection.category == cat)).all()
            for r in rows:
                path = settings.media_dir / (r.image_url or "").rsplit("/", 1)[-1]
                img = cv2.imread(str(path)) if path.is_file() else None
                if img is None:
                    missing += 1
                    continue
                r.embedding = np.asarray(eng.analyze(img, cat)["embedding"], np.float32).tobytes()
                done += 1
            db.commit()
        print(f"[{cat}] re-embedded {done} inspection(s)" + (f", {missing} without a stored image" if missing else ""))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
