"""FastAPI application: REST API + the web dashboard (served from /frontend).

Run from the project root:
    python -m uvicorn app.main:app --app-dir backend --port 8000
"""
from __future__ import annotations

import json
import logging
import threading
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

import cv2

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import func, select

from .agents.base import AGENTS
from .agents.graph import engine_name
from .agents.knowledge import FAMILIES, PRODUCTS, family_of, pretty
from .core.config import settings
from .core.database import Inspection, SessionLocal, init_db, utcnow
from .core.paths import model_dir, resolve_data_path
from .services import AnalysisError, analyze_image, decode_image
from .vision.engine import IMG_EXT, get_engine, marked_map, save_visuals
from .vision.vector_store import store
from .vision.zeroshot import get_zeroshot
from . import products

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
STATE = {"ready": False, "warmup_error": None}


def _warmup() -> None:
    try:
        products.load_user_products()
        get_engine().warmup()
        STATE["ready"] = True
        log.info("Models ready on %s", get_engine().device)
    except Exception as exc:  # surface in /api/health instead of crashing
        STATE["warmup_error"] = str(exc)
        log.exception("Warm-up failed")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    n = store.rebuild()
    log.info("FAISS indexes rebuilt from %d stored inspections", n)
    threading.Thread(target=_warmup, daemon=True).start()
    yield


app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan,
              description="Image-based anomaly detection & root cause analysis with six cooperating agents.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def no_stale_frontend(request, call_next):
    """Browsers revalidate the dashboard's HTML/JS/CSS, so an updated UI shows up on a normal reload."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response
settings.ensure_dirs()
app.mount("/media", StaticFiles(directory=settings.media_dir), name="media")
app.mount("/reports", StaticFiles(directory=settings.reports_dir), name="reports")
if settings.samples_dir.exists():
    app.mount("/samples", StaticFiles(directory=settings.samples_dir), name="samples")


# ------------------------------------------------------------------ system
@app.get("/api/health")
def health():
    eng = get_engine()
    return {"status": "ok", "ready": STATE["ready"], "warmup_error": STATE["warmup_error"],
            "device": eng.device if STATE["ready"] else None, "categories": len(eng.categories),
            "workflow": engine_name(), "database": settings.database_url.split(":")[0],
            "vector_index": store.size(), "version": settings.version, "zero_shot": get_zeroshot().available}


@app.get("/api/agents")
def agents():
    return AGENTS


def _metrics() -> dict:
    p = settings.results_dir / "metrics_mvtec_ad.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    rows = data.get("per_category", data) if isinstance(data, dict) else {}
    return rows if isinstance(rows, dict) else {}


@app.get("/api/categories")
def categories():
    eng = get_engine()
    metrics = _metrics()
    out = []
    for c in eng.categories:
        info_p = model_dir(c) / "train_info.json"
        info = json.loads(info_p.read_text()) if info_p.exists() else {}
        classes = info.get("classes", [])
        m = info.get("eval") or (metrics.get(c, {}) if isinstance(metrics.get(c), dict) else {})
        out.append({"name": c, "dataset": info.get("dataset", "MVTec AD"), **PRODUCTS.get(c, {"label": pretty(c)}),
                    "defect_types": [{"label": k, "pretty": pretty(k), "family": FAMILIES[family_of(k)]["label"]} for k in classes],
                    "has_classifier": (model_dir(c) / "classifier.pkl").exists(),
                    "metrics": m})
    return out


@app.get("/api/samples")
def samples():
    items = []
    if settings.samples_dir.exists():
        for p in sorted(settings.samples_dir.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            parts = p.stem.split("__")
            cat, label = (parts + ["", ""])[:2]
            items.append({"file": p.name, "url": f"/samples/{p.name}", "category": cat, "label": label,
                          "pretty": pretty(label)})
    return items


_REF_LOCK = threading.Lock()


@app.get("/api/reference/{category}")
def reference(category: str):
    """A known-GOOD part of this product, analysed by the same model, for side-by-side comparison
    in the 3D view. Picked from the held-out normal images (else a good demo sample) and cached."""
    eng = get_engine()
    if category not in eng.categories:
        raise HTTPException(404, f"Unknown product '{category}'")
    if not STATE["ready"]:
        raise HTTPException(503, "Models are still loading - try again in a few seconds.")
    cache = settings.media_dir / f"ref_{category}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    with _REF_LOCK:
        if cache.exists():
            return json.loads(cache.read_text())
        candidates = []
        # skip the held-out good images that are also demo samples, so "inspected vs reference" never shows one image twice
        demo_ids = {p.stem.split("__")[-1] for p in settings.samples_dir.glob(f"{category}__good__*")}
        info = model_dir(category) / "train_info.json"
        if info.exists():
            for rel in json.loads(info.read_text()).get("good_holdout", [])[:8]:
                if Path(rel.replace("\\", "/")).stem in demo_ids:
                    continue
                candidates.append(resolve_data_path(rel))
        candidates += sorted(settings.samples_dir.glob(f"{category}__good__*"))
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise HTTPException(404, f"No good reference image available for '{category}'")
        img = cv2.imread(str(path))
        v = eng.analyze(img, category)
        flagged = v["score01"] >= 0.5
        shown, regs = marked_map(v["map01"], flagged)
        urls = save_visuals(img, shown, f"ref_{category}", marks=flagged, regions=regs)
        h, w = img.shape[:2]
        out = {"category": category, "product": PRODUCTS.get(category, {"label": pretty(category)}),
               "file": path.name, "anomaly_score": round(v["score01"], 4), "is_anomalous": v["score01"] >= 0.5,
               "image_size": [w, h], "visuals": urls}
        cache.write_text(json.dumps(out))
        return out


# ------------------------------------------------------------------ analyse
async def _read_limited(file: UploadFile) -> bytes:
    """Read an upload, refusing it as soon as it passes the size limit (never the whole file into memory)."""
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"{file.filename or 'Image'} is larger than {settings.max_upload_mb} MB")
    return data


@app.post("/api/analyze")
async def analyze(file: UploadFile | None = File(None), sample: str | None = Form(None),
                  category: str = Form("auto"), machine_id: str | None = Form(None),
                  production_line: str | None = Form(None), shift: str | None = Form(None),
                  operator: str | None = Form(None), temperature_c: str | None = Form(None),
                  humidity_pct: str | None = Form(None), hours_since_maintenance: str | None = Form(None),
                  notes: str | None = Form(None)):
    if not STATE["ready"]:
        raise HTTPException(503, STATE["warmup_error"] or "Models are still loading - try again in a few seconds.")
    if file is not None and file.filename:
        data = await _read_limited(file)
        name = file.filename
    elif sample:
        p = (settings.samples_dir / sample).resolve()
        if p.parent != settings.samples_dir.resolve() or not p.is_file():
            raise HTTPException(404, "Sample not found")
        data, name = p.read_bytes(), p.name
    else:
        raise HTTPException(400, "Upload an image file or choose a sample.")
    meta = dict(machine_id=machine_id, production_line=production_line, shift=shift, operator=operator,
                temperature_c=temperature_c, humidity_pct=humidity_pct,
                hours_since_maintenance=hours_since_maintenance, notes=notes)
    try:
        # The models take 0.3 s to a minute per image: run them in a worker thread so the server
        # keeps answering other requests (status, dashboard, other users) in the meantime.
        img = await run_in_threadpool(decode_image, data)
        return await run_in_threadpool(analyze_image, img, name, category=category, metadata=meta)
    except AnalysisError as exc:
        raise HTTPException(422, str(exc))
    except KeyError as exc:
        raise HTTPException(400, str(exc))


# ------------------------------------------------------------------ history
@app.get("/api/inspections")
def inspections(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), category: str | None = None,
                status: str | None = None, source: str | None = None, q: str | None = None):
    with SessionLocal() as db:
        stmt = select(Inspection)
        if category:
            stmt = stmt.where(Inspection.category == category)
        if status == "defective":
            stmt = stmt.where(Inspection.is_anomalous.is_(True))
        elif status == "normal":
            stmt = stmt.where(Inspection.is_anomalous.is_(False))
        if source:
            stmt = stmt.where(Inspection.source == source)
        if q:
            like = f"%{q}%"
            stmt = stmt.where(Inspection.filename.ilike(like) | Inspection.machine_id.ilike(like)
                              | Inspection.defect_type.ilike(like) | Inspection.root_cause.ilike(like))
        total = db.scalar(select(func.count()).select_from(stmt.subquery()))
        rows = db.scalars(stmt.order_by(Inspection.created_at.desc(), Inspection.id.desc()).offset(offset).limit(limit)).all()
        return {"total": total, "items": [r.summary() for r in rows]}


@app.get("/api/inspections/{iid}")
def inspection(iid: int):
    with SessionLocal() as db:
        r = db.get(Inspection, iid)
        if r is None:
            raise HTTPException(404, "Inspection not found")
        return {**r.summary(), "result": r.result, "processing_ms": r.processing_ms}


class Feedback(BaseModel):
    defect_type: str | None = None
    root_cause_id: str | None = None
    confirmed: bool = True


@app.post("/api/inspections/{iid}/feedback")
def feedback(iid: int, fb: Feedback):
    """An engineer confirms or corrects the diagnosis; retrieval then weights it double."""
    with SessionLocal() as db:
        r = db.get(Inspection, iid)
        if r is None:
            raise HTTPException(404, "Inspection not found")
        result = dict(r.result or {})
        if fb.defect_type:
            r.true_label = fb.defect_type
        if fb.root_cause_id:
            causes = (result.get("root_cause") or {}).get("causes", [])
            match = next((c for c in causes if c["id"] == fb.root_cause_id), None)
            if match is None:
                raise HTTPException(400, "Unknown root cause id for this inspection")
            r.root_cause = match["name"]
            rc = dict(result["root_cause"])
            rc.update(top_id=match["id"], top_cause=match["name"], confirmed_by_engineer=True)
            result["root_cause"] = rc
            r.result = result
        r.confirmed = fb.confirmed
        db.commit()
        return r.summary()


@app.delete("/api/inspections/{iid}")
def delete_inspection(iid: int):
    with SessionLocal() as db:
        r = db.get(Inspection, iid)
        if r is None:
            raise HTTPException(404, "Inspection not found")
        files = [r.image_url, r.heatmap_url, r.overlay_url, r.heat_rgba_url, r.report_url]
        db.delete(r)
        db.commit()
    store.rebuild()
    _remove_files(files)
    return {"deleted": iid}


def _remove_files(urls: list[str | None]) -> None:
    """Delete an inspection's images and report, so they don't pile up (and a reused id can't show an old report)."""
    roots = {"/media/": settings.media_dir, "/reports/": settings.reports_dir}
    for url in urls:
        for prefix, root in roots.items():
            if url and url.startswith(prefix):
                p = (root / url[len(prefix):]).resolve()
                if p.parent == root.resolve():
                    p.unlink(missing_ok=True)


# ------------------------------------------------------------------ dashboard
@app.get("/api/stats")
def stats(days: int = Query(30, ge=1, le=365), include_seed: bool = True):
    since = utcnow() - timedelta(days=days)
    with SessionLocal() as db:
        stmt = select(Inspection).where(Inspection.created_at >= since)
        if not include_seed:
            stmt = stmt.where(Inspection.source != "seed")
        rows = db.scalars(stmt).all()
        all_total = db.scalar(select(func.count()).select_from(Inspection)) or 0
    total = len(rows)
    defects = [r for r in rows if r.is_anomalous]
    by_day: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        d = r.created_at.date().isoformat()
        by_day[d][0] += 1
        by_day[d][1] += int(r.is_anomalous)
    day0 = since.date()
    timeline = []
    for i in range(days + 1):
        d = (day0 + timedelta(days=i)).isoformat()
        n, k = by_day.get(d, [0, 0])
        timeline.append({"date": d, "inspections": n, "defects": k})
    by_cat = defaultdict(lambda: {"inspections": 0, "defects": 0})
    for r in rows:
        by_cat[r.category]["inspections"] += 1
        by_cat[r.category]["defects"] += int(r.is_anomalous)
    sev = Counter(r.severity for r in defects)
    fam = Counter(FAMILIES[r.defect_family]["label"] if r.defect_family in FAMILIES else "Unknown" for r in defects)
    causes = Counter(r.root_cause for r in defects if r.root_cause)
    machines = Counter(r.machine_id for r in defects if r.machine_id)
    recent = sorted(rows, key=lambda r: (r.created_at, r.id), reverse=True)[:8]
    avg_ms = sum(r.processing_ms for r in rows if r.source != "seed") / max(1, sum(r.source != "seed" for r in rows))
    return {
        "window_days": days, "total": total, "all_time_total": all_total, "defects": len(defects),
        "defect_rate": round(len(defects) / total, 4) if total else 0.0,
        "critical": sev.get("critical", 0) + sev.get("high", 0),
        "avg_processing_ms": round(avg_ms, 1),
        "timeline": timeline,
        "by_category": sorted(({"category": c, **v} for c, v in by_cat.items()), key=lambda d: -d["inspections"]),
        "severity": [{"severity": s, "count": sev.get(s, 0)} for s in ("critical", "high", "medium", "low")],
        "families": [{"family": k, "count": n} for k, n in fam.most_common(8)],
        "root_causes": [{"root_cause": k, "count": n} for k, n in causes.most_common(6)],
        "machines": [{"machine_id": k, "count": n} for k, n in machines.most_common(6)],
        "recent": [r.summary() for r in recent],
    }


# ------------------------------------------------------------------ products / data
@app.get("/api/products/inventory")
def product_inventory():
    rows = products.inventory()
    zs = settings.results_dir / "zero_shot_results.json"
    return {"products": rows, "totals": products.totals(rows),
            "zero_shot": {"available": get_zeroshot().available,
                          "results": json.loads(zs.read_text()) if zs.exists() else None}}


@app.post("/api/products")
async def add_product(name: str = Form(...), material: str = Form(""), process: str = Form(""),
                      defect_type: str = Form("defective"), good: list[UploadFile] = File(...),
                      defective: list[UploadFile] | None = File(None)):
    if not STATE["ready"]:
        raise HTTPException(503, "Models are still loading - try again in a few seconds.")
    if len(good) > 300:
        raise HTTPException(413, "At most 300 good photos per product.")
    good_b = [await _read_limited(f) for f in good]
    bad_b = [(await _read_limited(f), defect_type or "defective") for f in (defective or []) if f.filename]
    try:
        # decoding up to 300 photos takes seconds: keep it off the event loop
        job = await run_in_threadpool(products.start_job, name, good_b, bad_b, material, process)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return job


@app.get("/api/products/jobs/{job_id}")
def product_job(job_id: str):
    job = products.JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "No such training job")
    return {**job, "elapsed_s": round(__import__("time").time() - job["started"], 1)}


@app.delete("/api/products/{slug}")
def remove_product(slug: str):
    try:
        products.delete_product(slug)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"deleted": slug}


@app.get("/api/model-metrics")
def model_metrics():
    p = settings.results_dir / "metrics_mvtec_ad.json"
    return JSONResponse(json.loads(p.read_text()) if p.exists() else {})


# ------------------------------------------------------------------ frontend
app.mount("/static", StaticFiles(directory=settings.frontend_dir), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(settings.frontend_dir / "index.html")
