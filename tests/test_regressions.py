"""Regression tests for bugs fixed in December 2026. Fast: none of them loads the vision models.

    python -m pytest tests -q
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import main, products  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.core.database import Inspection, SessionLocal  # noqa: E402


@pytest.fixture
def ready(monkeypatch):
    """Pretend the models finished loading, without loading them."""
    monkeypatch.setitem(main.STATE, "ready", True)


def _a_sample() -> str:
    return next(p.name for p in sorted(settings.samples_dir.iterdir()) if p.suffix.lower() in {".png", ".jpg"})


def test_analyze_does_not_block_other_requests(ready, monkeypatch):
    """/api/analyze ran the models on the event loop, so the whole server froze while one image was analysed
    (43 s for a zero-shot image on CPU, during which even /api/health hung)."""
    def slow_analysis(img, name, **kw):
        time.sleep(1.5)
        return {"id": 0, "result": {}}
    monkeypatch.setattr(main, "analyze_image", slow_analysis)

    async def scenario():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            t = time.perf_counter()  # timed from the start: a blocked loop also delays the sleep below
            job = asyncio.create_task(c.post("/api/analyze", data={"sample": _a_sample()}))
            await asyncio.sleep(0.2)
            r = await c.get("/api/agents")
            quick = time.perf_counter() - t
            assert (await job).status_code == 200
            return r.status_code, quick

    status, quick = asyncio.run(scenario())
    assert status == 200
    assert quick < 1.0, f"/api/agents answered after {quick:.2f}s - it waited for the 1.5 s analysis"


def test_oversized_upload_rejected_before_analysis(ready, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    monkeypatch.setattr(main, "analyze_image", lambda *a, **k: pytest.fail("analysed an oversized upload"))
    r = TestClient(main.app).post("/api/analyze", files={"file": ("big.png", b"\0" * (1024 * 1024 + 10), "image/png")})
    assert r.status_code == 413


@pytest.mark.parametrize("query", ["limit=-1", "limit=0", "offset=-5"])
def test_inspection_list_rejects_bad_paging(query):
    """limit=-1 used to return every row in the database (SQLite treats a negative LIMIT as 'no limit')."""
    assert TestClient(main.app).get(f"/api/inspections?{query}").status_code == 422


def test_deleting_an_inspection_removes_its_files():
    stem = f"test_{uuid.uuid4().hex[:8]}"
    names = [f"{stem}_orig.jpg", f"{stem}_heat.jpg", f"{stem}_overlay.jpg", f"{stem}_heat.png"]
    for n in names:
        (settings.media_dir / n).write_bytes(b"x")
    report = settings.reports_dir / f"{stem}.html"
    report.write_text("x")
    with SessionLocal() as db:
        row = Inspection(source="test", filename="t.png", category="bottle", anomaly_score=0.1, is_anomalous=False,
                         image_url=f"/media/{names[0]}", heatmap_url=f"/media/{names[1]}",
                         overlay_url=f"/media/{names[2]}", heat_rgba_url=f"/media/{names[3]}",
                         report_url=f"/reports/{report.name}", result={})
        db.add(row)
        db.commit()
        iid = row.id
    r = TestClient(main.app).delete(f"/api/inspections/{iid}")
    assert r.status_code == 200
    left = [n for n in names if (settings.media_dir / n).exists()] + ([report.name] if report.exists() else [])
    assert not left, f"left behind: {left}"


@pytest.mark.parametrize("name", ["zero shot", "Zero_Shot", "auto"])
def test_reserved_product_names_refused(name):
    """A product called 'zero shot' or 'auto' could never be selected (those values mean any-part mode / auto-detect)
    and its 64-d embeddings would be mixed into the 512-d zero-shot search index."""
    with pytest.raises(ValueError, match="reserved"):
        products.start_job(name, [b""] * 10, [])


def test_prototype_cache_file_is_closed(tmp_path, monkeypatch):
    """np.load() of the product-recogniser cache was never closed, leaving the file open."""
    from app.vision.engine import VisionEngine
    cache = tmp_path / "category_prototypes.npz"
    np.savez(cache, a=np.ones((1, 4), np.float32), b=np.zeros((1, 4), np.float32))
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    eng = VisionEngine.__new__(VisionEngine)
    eng.categories, eng._centroids = ["a", "b"], None
    protos = eng._ensure_centroids()
    assert set(protos) == {"a", "b"}
    os.remove(cache)  # fails on Windows while the file is still open


def test_times_come_back_marked_as_utc():
    """SQLite drops the time zone: created_at came back as '2026-12-12T06:17:04' and the browser showed a UTC time
    as local time (5.5 hours off in India)."""
    from datetime import datetime, timedelta, timezone
    ist = timezone(timedelta(hours=5, minutes=30))
    when = datetime(2026, 12, 12, 11, 47, tzinfo=ist)
    with SessionLocal() as db:
        row = Inspection(source="test", filename="t.png", category="bottle", anomaly_score=0.1, is_anomalous=False,
                         image_url="/media/x", heatmap_url="/media/x", overlay_url="/media/x", heat_rgba_url="/media/x",
                         result={}, created_at=when)
        db.add(row)
        db.commit()
        iid = row.id
    try:
        r = TestClient(main.app).get(f"/api/inspections/{iid}")
        stamp = datetime.fromisoformat(r.json()["created_at"])
        assert stamp.tzinfo is not None and stamp == when, r.json()["created_at"]
        assert TestClient(main.app).get("/api/stats?days=365").status_code == 200  # date filters still work
    finally:
        with SessionLocal() as db:
            db.delete(db.get(Inspection, iid))
            db.commit()


def test_reinspected_image_does_not_vote_for_itself(monkeypatch):
    """Inspecting the same sample again found its own earlier copies at 100% similarity, and their auto-assigned
    root cause counted as '4 similar past cases' of evidence (the system reinforcing its own guess)."""
    from app.agents import retrieval

    def row(cause, confirmed=False):
        return Inspection(source="test", filename="t.png", category="bottle", anomaly_score=0.9, is_anomalous=True,
                          defect_type="crack", confirmed=confirmed, image_url="/media/x", heatmap_url="/media/x",
                          overlay_url="/media/x", heat_rgba_url="/media/x",
                          result={"root_cause": {"top_id": cause}})
    with SessionLocal() as db:
        rows = [row("guess"), row("guess"), row("real"), row("checked", confirmed=True)]
        db.add_all(rows)
        db.commit()
        same1, same2, other, same_confirmed = (r.id for r in rows)
    try:
        hits = [(same1, 1.0), (same2, 0.999), (same_confirmed, 0.998), (other, 0.8)]
        monkeypatch.setattr(retrieval.store, "search", lambda *a, **k: hits)
        out = retrieval.retrieval_agent({"detection": {"category": "bottle"}, "vision": {"embedding": np.zeros(64)}})
        ids = [c["id"] for c in out["retrieval"]["similar_cases"]]
        assert ids == [same_confirmed, other], ids  # unconfirmed repeats dropped, the confirmed one kept once
        assert out["retrieval"]["repeat_of"] == sorted([same1, same2, same_confirmed])
    finally:
        with SessionLocal() as db:
            for i in (same1, same2, other, same_confirmed):
                db.delete(db.get(Inspection, i))
            db.commit()


def test_retrieval_survives_a_stored_case_without_root_cause(monkeypatch):
    """A stored defect whose root_cause is null made the retrieval agent crash ('NoneType' has no attribute 'get')."""
    from app.agents import retrieval
    with SessionLocal() as db:
        row = Inspection(source="test", filename="t.png", category="bottle", anomaly_score=0.9, is_anomalous=True,
                         defect_type="crack", image_url="/media/x", heatmap_url="/media/x", overlay_url="/media/x",
                         heat_rgba_url="/media/x", result={"root_cause": None})
        db.add(row)
        db.commit()
        iid = row.id
    try:
        monkeypatch.setattr(retrieval.store, "search", lambda *a, **k: [(iid, 0.9)])
        out = retrieval.retrieval_agent({"detection": {"category": "bottle"}, "vision": {"embedding": np.zeros(64)}})
        assert out["trace"][0]["status"] == "completed", out
        assert out["retrieval"]["similar_cases"][0]["root_cause_id"] is None
    finally:
        with SessionLocal() as db:
            db.delete(db.get(Inspection, iid))
            db.commit()
