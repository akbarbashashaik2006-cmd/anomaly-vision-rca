"""Product catalogue: what every trained model was trained and tested on, and
"Add a new product": train a PatchCore model on the user's own photos in the
background, calibrate it and add it to auto-detect without a restart.

How many photos: PatchCore learns what a GOOD part looks like, so it needs
normal photos of the same part, framed the same way (same camera distance,
background and lighting): 20-50 is good, 10 is the minimum. Defective photos are
optional; with them the threshold is tuned instead of set from normal photos only,
and with enough of them part are held out to measure accuracy.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from anomaly_vision.classifier import DefectClassifier
from anomaly_vision.patchcore import PatchCore, PatchCoreConfig
from anomaly_vision.pipeline import analyze_paths

from .agents.knowledge import PRODUCTS, pretty
from .core.config import settings
from .core.paths import model_dir, model_dirs, to_project_relative
from .vision.engine import IMG_EXT, get_engine
from .vision.imageio import ImageReadError, read_image

log = logging.getLogger("products")
MIN_GOOD = 10
# Words the Inspect page already uses as product choices ("auto" = auto-detect, "zero_shot" = any-part mode).
RESERVED = {"auto", "zero_shot"}
JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
USER_DIR = settings.data_dir / "user_products"


# ------------------------------------------------------------------ catalogue
def _metrics() -> dict:
    p = settings.results_dir / "metrics_mvtec_ad.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    return data.get("per_category", data) if isinstance(data, dict) else {}


def _type_of(path: str) -> str:
    return Path(path.replace("\\", "/")).parent.name


def inventory() -> list[dict]:
    metrics = _metrics()
    rows = []
    for d in model_dirs().values():
        info_p = d / "train_info.json"
        if not (d / "patchcore.json").exists() or not info_p.exists():
            continue
        info = json.loads(info_p.read_text())
        defects = info.get("classifier_train", []) + info.get("classifier_holdout", [])
        m = info.get("eval") or (metrics.get(d.name) if isinstance(metrics.get(d.name), dict) else {}) or {}
        rows.append({
            "name": d.name,
            "label": PRODUCTS.get(d.name, {}).get("label", pretty(d.name)),
            "dataset": info.get("dataset", "MVTec AD"),
            "user_added": bool(info.get("user_added")),
            "license": info.get("license") or ("your own photos" if info.get("user_added") else "CC BY-NC-SA 4.0"),
            "train_available": info.get("n_train_available"),
            "threshold_mode": info.get("threshold_mode"),
            "train_normal": int(info.get("n_fit", 0)) + int(info.get("n_calibration", 0)),
            "test_normal": len(info.get("good_tune", [])) + len(info.get("good_holdout", [])),
            "test_defective": len(defects),
            "defect_types": dict(sorted(Counter(_type_of(p) for p in defects).items())),
            "image_auroc": m.get("image_auroc"),
            "pixel_auroc": m.get("pixel_auroc"),
            "accuracy": m.get("threshold_accuracy"),
            "recall": m.get("threshold_recall"),
            "false_alarm_rate": m.get("threshold_false_positive_rate"),
            "defect_type_accuracy": m.get("defect_type_accuracy"),
            "eval_note": m.get("note", "held-out test images"),
            "has_classifier": (d / "classifier.pkl").exists(),
            "trained_at": info.get("trained_at"),
        })
    order = {"MVTec AD": 0, "VisA": 1, "MPDD": 2, "BTAD": 3, "User-added": 4}
    rows.sort(key=lambda r: (order.get(r["dataset"], 9), r["label"].lower()))
    return rows


def totals(rows: list[dict]) -> dict:
    by_ds: dict[str, dict] = {}
    for r in rows:
        t = by_ds.setdefault(r["dataset"], {"products": 0, "train_normal": 0, "test_normal": 0, "test_defective": 0})
        t["products"] += 1
        for k in ("train_normal", "test_normal", "test_defective"):
            t[k] += r[k]
    all_ = {k: sum(t[k] for t in by_ds.values()) for k in ("products", "train_normal", "test_normal", "test_defective")}
    return {"by_dataset": by_ds, "all": all_}


# ------------------------------------------------------------------ add a product
def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s[:40] or "product"


def _decode(data: bytes) -> np.ndarray | None:
    """Same reader as Inspect (AVIF / iPhone HEIC too), so a product can be taught with phone photos."""
    try:
        return read_image(data, max_side=1024)
    except ImageReadError:
        return None


def start_job(name: str, good: list[bytes], defective: list[tuple[bytes, str]], material: str = "", process: str = "") -> dict:
    slug = slugify(name)
    if slug in RESERVED:
        raise ValueError(f"'{name.strip()}' is a reserved name on the Inspect page - choose another name.")
    eng = get_engine()
    existing = model_dir(slug) / "train_info.json"
    if slug in eng.categories and not (existing.exists() and json.loads(existing.read_text()).get("user_added")):
        raise ValueError(f"'{slug}' is already a trained product - choose another name.")
    good_imgs = [g for g in (_decode(b) for b in good) if g is not None]
    bad_imgs = [(g, t) for g, t in ((_decode(b), t) for b, t in defective) if g is not None]
    if len(good_imgs) < MIN_GOOD:
        raise ValueError(f"Need at least {MIN_GOOD} readable photos of GOOD parts (got {len(good_imgs)}). 20-50 is better.")
    job = {"id": uuid.uuid4().hex[:10], "slug": slug, "name": name.strip() or slug, "status": "running", "step": "Queued",
           "progress": 0.0, "started": time.time(), "result": None, "error": None,
           "n_good": len(good_imgs), "n_defective": len(bad_imgs)}
    with _JOBS_LOCK:  # check-and-register in one step, so two uploads can't train the same product at once
        if any(j["slug"] == slug and j["status"] == "running" for j in JOBS.values()):
            raise ValueError(f"'{slug}' is already being trained.")
        JOBS[job["id"]] = job
    threading.Thread(target=_run, args=(job, good_imgs, bad_imgs, material, process), daemon=True).start()
    return job


def _step(job, text, p):
    job["step"], job["progress"] = text, p
    log.info("[%s] %s", job["slug"], text)


def _run(job, good_imgs, bad_imgs, material, process):
    try:
        _train(job, good_imgs, bad_imgs, material, process)
        job["status"] = "done"
        _step(job, "Ready - added to auto-detect", 1.0)
    except Exception as exc:  # report in the UI
        log.exception("training %s failed", job["slug"])
        job["status"], job["error"] = "failed", str(exc)


def _train(job, good_imgs, bad_imgs, material, process):
    slug, eng = job["slug"], get_engine()
    rng = np.random.default_rng(0)
    root = USER_DIR / slug
    if root.exists():
        shutil.rmtree(root)
    _step(job, "Saving photos", 0.05)

    def save(img, sub, i):
        p = root / sub / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img)
        return str(p)

    order = rng.permutation(len(good_imgs))
    good_paths = [save(good_imgs[i], "good", k) for k, i in enumerate(order)]
    bad = [(save(img, f"defect/{slugify(t) or 'defective'}", k), slugify(t) or "defective") for k, (img, t) in enumerate(bad_imgs)]

    # split the good photos: fit / calibration / held-out (held-out only when there are enough)
    n = len(good_paths)
    n_hold = max(3, n // 5) if n >= 20 else 0
    n_cal = max(3, n // 5)
    hold, cal, fit = good_paths[:n_hold], good_paths[n_hold:n_hold + n_cal], good_paths[n_hold + n_cal:]
    # defects: half tune the threshold, half held out when there are >= 6
    bad = [bad[i] for i in rng.permutation(len(bad))]
    if len(bad) >= 6:
        k = len(bad) // 2
        bad_tune, bad_hold = bad[:k], bad[k:]
    else:
        bad_tune, bad_hold = bad, []

    read = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)  # noqa: E731
    with eng._lock:  # one GPU job at a time; inspections wait (a few seconds)
        _step(job, f"Learning normal appearance from {len(fit)} photos (memory bank)", 0.15)
        base_cfg = json.loads((model_dir(eng.categories[0]) / "patchcore.json").read_text())["config"]
        patches = (base_cfg["image_size"] // 8) ** 2
        ratio = float(min(0.5, max(0.01, 4000 / (len(fit) * patches))))
        cfg = PatchCoreConfig(image_size=base_cfg["image_size"], embed_dim=base_cfg["embed_dim"], coreset_ratio=ratio)
        model = PatchCore(cfg, eng.extractor)
        model.fit([read(p) for p in fit])
        _step(job, "Calibrating the decision threshold", 0.55)
        model.calibrate([read(p) for p in cal])
        mode = "normal_only"
        if bad_tune:
            _step(job, f"Tuning the threshold with {len(bad_tune)} defective photos", 0.65)
            tune = [p for p, _ in bad_tune] + cal
            res = analyze_paths(model, tune)
            labels = np.array([1] * len(bad_tune) + [0] * len(cal))
            model.tune_thresholds(np.array([r["raw_score"] for r in res]), labels, [r["raw_map"] for r in res],
                                  [np.zeros(r["raw_map"].shape, np.uint8) for r in res])
            mode = model.calibration.get("mode", "normal_only")
        out = settings.models_dir / "user" / slug
        if out.exists():
            shutil.rmtree(out)
        model.save(str(out))
        types = Counter(t for _, t in bad_tune)
        classes = None
        if len(types) >= 2 and min(types.values()) >= 2:
            _step(job, "Training the defect-type classifier", 0.75)
            res = analyze_paths(model, [p for p, _ in bad_tune])
            normal = analyze_paths(model, cal)
            DefectClassifier().fit(np.stack([r["clf_input"] for r in res]), [t for _, t in bad_tune],
                                   np.stack([r["pooled"] for r in res + normal])).save(str(out))
            classes = sorted(types)

        _step(job, "Evaluating", 0.85)
        ev = _evaluate(model, hold, [p for p, _ in bad_hold], cal, [p for p, _ in bad_tune])
        rel = to_project_relative
        info = {"category": slug, "dataset": "User-added", "user_added": True, "trained_at": time.strftime("%Y-%m-%d %H:%M"),
                "n_fit": len(fit), "n_calibration": len(cal), "memory_bank": int(model.memory.shape[0]),
                "calibration": model.calibration, "threshold_mode": mode,
                "classifier_train": [rel(p) for p, _ in bad_tune], "classifier_holdout": [rel(p) for p, _ in bad_hold],
                "good_tune": [rel(p) for p in cal], "good_holdout": [rel(p) for p in hold], "eval": ev,
                "dataset_root": rel(root),
                "product": {"label": job["name"], "material": material or "-", "process": process or "-",
                            "dataset": "User-added"}}
        if classes:
            info["classes"] = classes
        (out / "train_info.json").write_text(json.dumps(info, indent=2))
        (out / "product.json").write_text(json.dumps(info["product"], indent=2))

        _step(job, "Adding to auto-detect", 0.93)
        for p in settings.media_dir.glob(f"ref_{slug}*"):  # stale good reference of an earlier version
            p.unlink()
        PRODUCTS[slug] = info["product"]
        eng.register_category(slug, [read(p) for p in fit[:12]])
        # demo samples so the product shows up in the Inspect sample picker
        for old in settings.samples_dir.glob(f"{slug}__*"):
            old.unlink()
        for i, p in enumerate((hold or cal)[:1]):
            shutil.copy(p, settings.samples_dir / f"{slug}__good__{i:03d}.png")
        for i, (p, t) in enumerate((bad_hold or bad_tune)[:2]):
            shutil.copy(p, settings.samples_dir / f"{slug}__{t}__{i:03d}.png")
    job["result"] = {"category": slug, "threshold_mode": mode, "memory_bank": int(model.memory.shape[0]),
                     "n_fit": len(fit), "n_calibration": len(cal), "eval": ev, "classes": classes}


def _evaluate(model, good_hold, bad_hold, good_tune, bad_tune) -> dict:
    """Held-out accuracy when there are held-out photos; otherwise the fit on the tuning photos, flagged as such."""
    held = bool(good_hold and bad_hold)
    g, b = (good_hold, bad_hold) if held else (good_tune, bad_tune)
    if not b:
        res = analyze_paths(model, g)
        fa = float(np.mean([r["score01"] >= 0.5 for r in res])) if res else None
        return {"note": "no defective photos given - threshold set from normal photos only; "
                        + ("false-alarm rate on held-out good photos" if good_hold else "false-alarm rate on calibration photos"),
                "threshold_false_positive_rate": fa, "n_good": len(g), "n_defective": 0}
    rg, rb = analyze_paths(model, g), analyze_paths(model, b)
    s = np.array([r["score01"] for r in rg + rb])
    y = np.array([0] * len(rg) + [1] * len(rb))
    pred = s >= 0.5
    from sklearn.metrics import roc_auc_score
    return {"note": "held-out photos (not used for training or tuning)" if held
            else "photos also used to tune the threshold (too few to hold out - add more for an honest score)",
            "image_auroc": float(roc_auc_score(y, s)), "threshold_accuracy": float((pred == y).mean()),
            "threshold_recall": float(pred[y == 1].mean()), "threshold_false_positive_rate": float(pred[y == 0].mean()),
            "n_good": len(rg), "n_defective": len(rb)}


def delete_product(slug: str) -> None:
    info_p = model_dir(slug) / "train_info.json"
    if not info_p.exists() or not json.loads(info_p.read_text()).get("user_added"):
        raise ValueError("Only user-added products can be deleted here.")
    eng = get_engine()
    with eng._lock:
        eng.unregister_category(slug)
        shutil.rmtree(model_dir(slug), ignore_errors=True)
        shutil.rmtree(USER_DIR / slug, ignore_errors=True)
        for p in [*settings.samples_dir.glob(f"{slug}__*"), *settings.media_dir.glob(f"ref_{slug}*")]:
            p.unlink()
        PRODUCTS.pop(slug, None)


def load_user_products() -> None:
    """At start-up: product labels for user-added / extra-dataset models."""
    for p in [*settings.models_dir.glob("*/*/product.json"), *settings.models_dir.glob("*/product.json")]:
        PRODUCTS.setdefault(p.parent.name, json.loads(p.read_text()))
