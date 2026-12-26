"""Smoke tests for the whole app: paths, models, API, the six-agent workflow and zero-shot mode.

    python -m pytest tests -q

Loads the real models (GPU if available), so the first test takes ~20-40 s. Inspections created
here are deleted again; nothing else in data/ is changed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.paths import model_dirs, resolve_data_path  # noqa: E402


def test_everything_lives_in_the_project_folder():
    for p in (settings.models_dir, settings.dataset_dir, settings.datasets_dir, settings.data_dir,
              settings.samples_dir, settings.clip_weights):
        assert ROOT.resolve() in Path(p).resolve().parents, p
    assert settings.clip_weights.exists()
    assert settings.backbone_weights and Path(settings.backbone_weights).exists()


def test_all_trained_products_found_and_their_images_resolve():
    dirs = model_dirs()
    assert len(dirs) >= 36
    for name, d in dirs.items():
        info = (d / "train_info.json").read_text()
        import json
        holdout = json.loads(info).get("good_holdout", [])
        assert holdout, name
        assert resolve_data_path(holdout[0]).exists(), (name, holdout[0])


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        import time
        for _ in range(240):
            if c.get("/api/health").json()["ready"]:
                break
            time.sleep(0.5)
        yield c


def test_health(client):
    h = client.get("/api/health").json()
    assert h["ready"] and h["categories"] >= 36 and h["zero_shot"]


def test_inventory(client):
    inv = client.get("/api/products/inventory").json()
    assert inv["totals"]["all"]["products"] >= 36
    assert {"MVTec AD", "VisA", "MPDD", "BTAD"} <= set(inv["totals"]["by_dataset"])


@pytest.mark.parametrize("sample_prefix", ["bottle__broken_large", "visa_pcb4__", "mpdd_metal_plate__", "btad_01__"])
def test_sample_through_six_agents(client, sample_prefix):
    s = next(x for x in client.get("/api/samples").json() if x["file"].startswith(sample_prefix))
    r = client.post("/api/analyze", data={"sample": s["file"], "category": "auto"})
    assert r.status_code == 200, r.text
    x = r.json()
    assert x["result"]["detection"]["category"] == s["category"]
    assert len(x["result"]["trace"]) == 6
    ref = client.get(f"/api/reference/{s['category']}")  # 3D good reference
    assert ref.status_code == 200 and not ref.json()["is_anomalous"]
    client.delete(f"/api/inspections/{x['id']}")


def test_unknown_part_goes_to_zero_shot(client):
    import cv2
    import numpy as np
    img = np.full((400, 400, 3), 90, np.uint8)
    cv2.circle(img, (200, 200), 120, (40, 60, 200), -1)  # nothing like a trained product
    ok, buf = cv2.imencode(".png", img)
    r = client.post("/api/analyze", files={"file": ("unknown.png", buf.tobytes(), "image/png")}, data={"category": "auto"})
    assert r.status_code == 200, r.text
    det = r.json()["result"]["detection"]
    assert det["category"] == "zero_shot" and "zero_shot" in det
    client.delete(f"/api/inspections/{r.json()['id']}")
