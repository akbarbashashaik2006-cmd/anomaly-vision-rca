"""Test "Add a product" through the running web app's API, then remove the test product.

    python scripts/test_add_product.py [--url http://localhost:8000] [--keep]

Uses MPDD connector photos as a stand-in for "your own part": 20 good photos + 6 defective
ones (parts mismatch). Checks that training finishes, that held-out accuracy is reported, that
the product appears in auto-detect and on the inventory, and that inspecting a held-out photo
of it works end to end.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests

SRC = Path(__file__).resolve().parents[1] / "datasets" / "mpdd" / "connector"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    good = sorted((SRC / "train" / "good").glob("*"))[:20]
    bad = sorted((SRC / "test" / "parts_mismatch").glob("*"))[:6]
    files = [("good", (p.name, p.read_bytes(), "image/jpeg")) for p in good]
    files += [("defective", (p.name, p.read_bytes(), "image/jpeg")) for p in bad]
    t0 = time.time()
    r = requests.post(f"{a.url}/api/products", data={"name": "Test connector", "material": "steel", "process": "stamping",
                                                     "defect_type": "parts mismatch"}, files=files, timeout=60)
    r.raise_for_status()
    job = r.json()
    print("job", job["id"], job["slug"])
    while True:
        j = requests.get(f"{a.url}/api/products/jobs/{job['id']}", timeout=10).json()
        print(f"  {j['progress']:.0%} {j['step']}")
        if j["status"] != "running":
            break
        time.sleep(1)
    assert j["status"] == "done", j.get("error")
    print("trained in", round(time.time() - t0, 1), "s:", j["result"])
    inv = requests.get(f"{a.url}/api/products/inventory", timeout=30).json()
    mine = [p for p in inv["products"] if p["name"] == job["slug"]]
    assert mine and mine[0]["user_added"], "not in inventory"
    print("inventory:", mine[0])
    cats = [c["name"] for c in requests.get(f"{a.url}/api/categories", timeout=30).json()]
    assert job["slug"] in cats
    # held-out good + defective photo of the new product, auto-detect
    for p in [sorted((SRC / "test" / "good").glob("*"))[0], sorted((SRC / "test" / "parts_mismatch").glob("*"))[-1]]:
        res = requests.post(f"{a.url}/api/analyze", files={"file": (p.name, p.read_bytes(), "image/jpeg")},
                            data={"category": job["slug"]}, timeout=60).json()
        d = res["result"]["detection"]
        print(f"  {p.parent.name}/{p.name}: {'DEFECT' if d['is_anomalous'] else 'pass'} score {d['anomaly_score']:.2f}, "
              f"agents {[t['status'] for t in res['result']['trace']]}")
        requests.delete(f"{a.url}/api/inspections/{res['id']}", timeout=30)
    if not a.keep:
        requests.delete(f"{a.url}/api/products/{job['slug']}", timeout=30).raise_for_status()
        cats = [c["name"] for c in requests.get(f"{a.url}/api/categories", timeout=30).json()]
        assert job["slug"] not in cats
        print("deleted test product")
    print("OK")


if __name__ == "__main__":
    sys.exit(main())
