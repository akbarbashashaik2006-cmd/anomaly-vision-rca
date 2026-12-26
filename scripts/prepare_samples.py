"""Copy demo images into sample_images/ from the HELD-OUT split (images the
models never trained or tuned on): per category 1 good + up to 3 defect types.

    python scripts/prepare_samples.py
"""
from __future__ import annotations

import shutil

from _common import categories, label_of, settings, splits


def main() -> None:
    out = settings.samples_dir
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for cat in categories():
        s = splits(cat)
        picks = s["good_holdout"][:1]
        seen = set()
        for p in s["classifier_holdout"]:
            if label_of(p) not in seen and len(seen) < 3:
                seen.add(label_of(p))
                picks.append(p)
        for p in picks:
            if not p.exists():
                print("missing", p)
                continue
            dst = out / f"{cat}__{label_of(p)}__{p.stem}{p.suffix}"
            shutil.copy2(p, dst)
            n += 1
    print(f"{n} sample images written to {out}")


if __name__ == "__main__":
    main()
