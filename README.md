# AnomalyVision RCA - Image-Based Anomaly Detection & Root Cause Agent

Upload a photo of an industrial part and six cooperating AI agents tell you **whether it is defective, where, what kind of
defect it is, which past defects look the same, the probable root cause, and what to do about it**, with a heatmap and a
downloadable report. Everything runs locally on a laptop GPU (CPU also works, slower).

## 🎬 Watch the demo (1:15)

[![Play the demo video](docs/images/demo.jpg)](https://akbarbashashaik2006-cmd.github.io/?demo=anomaly)

### One photo in. The defect, the cause and the next step out.

Six AI agents work in order: find the defect, name it, look up similar past cases, rank the likely causes, suggest an
action and write the report.

- **89 %** of defects found and **94 %** of good parts passed, on **582** photos the models never saw
- **36** product types, recognised automatically
- Runs on a laptop, with no cloud service needed

**[▶ Play the video](https://akbarbashashaik2006-cmd.github.io/?demo=anomaly)** · *Narrated by an AI voice (ElevenLabs).*

![Dashboard](docs/images/dashboard.jpg)

*The dashboard, filled with demo history made by `scripts/seed_history.py`.*

```
Image ─► 1 Anomaly Detection ─(defect)─► 2 Defect Classification ─► 3 Similarity & Retrieval ─► 4 Root Cause ─► 5 Recommendation ─► 6 Report
                              └(normal)──────────────────────────────────────────────────────────────────────►┘
```

| Agent | What it does | How |
|---|---|---|
| 1. Anomaly Detection | Recognises the product, finds abnormal regions, builds the heatmap | PatchCore on Wide-ResNet50 patch features (PyTorch + timm), FAISS kNN, OpenCV |
| 2. Defect Classification | Names the defect type (crack, scratch, contamination…) | Classifier on anomaly-weighted CNN features (scikit-learn) |
| 3. Similarity & Retrieval | Finds the most similar historical defects | FAISS vector index over every stored inspection |
| 4. Root Cause Analysis | Ranks probable causes with evidence | Defect-pattern knowledge base + process metadata + confirmed history |
| 5. Recommendation | Disposition, corrective actions, preventive maintenance | Rules per cause and severity |
| 6. Report Generation | Self-contained HTML report (images embedded) with confidence scores; print to PDF | Python HTML rendering |

The agents are wired as a **LangGraph** `StateGraph`. History is stored with **SQLAlchemy** in SQLite by default, or
**PostgreSQL** by setting `DATABASE_URL` in `.env`. The web app is **FastAPI** + a dependency-free HTML/JS dashboard.

## Run it

First set up Python and the models (next sections). Then double-click `start.bat`, or run:

```powershell
.\run.ps1
```

It opens http://localhost:8000.

### What is not in this repository

Only the code and the measured results are here. These parts are too large, or belong to other people:

| Not included | How to get it |
|---|---|
| Datasets (MVTec AD, VisA, MPDD, BTAD, about 7 GB) | Download from their owners under their licences, then run `scripts/prepare_datasets.py` for VisA, MPDD and BTAD |
| Trained models (`models/`, about 500 MB) | Train them with `scripts/train_mvtec.py` and `scripts/train_extra.py` |
| Network weights (`weights/`) | The Wide-ResNet50 weights are downloaded by timm on first use. For zero-shot mode, put the CLIP ViT-B/16 weights at `weights/clip_vit_b16_openai.bin` |
| Demo photos (`sample_images/`) | Made from the datasets by `scripts/prepare_samples.py` |

**Tests**

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

The pytest suite (`tests/test_app.py`, ~15 s on the GPU) checks that every path is inside the project, every trained
product's images resolve, the API is healthy, a sample from each dataset runs through all six agents with a 3D good
reference, and an unknown part goes to zero-shot mode. Tests that need the trained models are skipped when `models/` is missing. The longer accuracy tests are `scripts/test_pipeline.py` and
`scripts/test_robustness.py`.

### Setup on another computer

```powershell
python -m venv .venv
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu124   # or plain "pip install torch" for CPU
.\.venv\Scripts\pip install -r requirements.txt
.\run.ps1
```

`run.ps1` uses `.venv` when it exists. `datasets/` is needed for training, the 3D good-reference view and the test
scripts, but not to inspect images once the models are trained.

## Using the website

| Page | What you can do |
|---|---|
| **Dashboard** | Inspections and defects per day, severity, problem machines, defects by product / family, top root causes, recent inspections |
| **Inspect images** | Drop **one image** for the full six-agent result, or **many images** (or *Select all* samples, Ctrl-click samples) for a **batch** with a live results table and CSV export |
| **Add product** | Teach a new part from your own photos (10+ good, optional defective). It trains in the background (about 10-60 s) and is added to auto-detect |
| **Trained products** | Every model: dataset, how many normal / defective photos it was trained and tested on, defect types, held-out accuracy. CSV / JSON export |
| **Defect history** | Search and filter every inspection; click one for the full result |
| **How it works** | The agent workflow, explainability and technology |

### 3D inspection

Every result (on *Inspect images* and when you open a case from *Defect history*) has two separate sections:
**Images (2D)** (overlay / original / heatmap / side by side) and **3D inspection**.

- The part is rendered as a lit 3D surface: relief comes from the photo, and anomalous areas are pressed in as craters
  using the model's anomaly map. A finer normal map from the same height field adds surface detail. The scene has a
  warm key light plus a cool fill, ACES tone mapping and a studio floor with soft contact shadows.
- **Inspected | Good reference | Side by side**: the good reference is a known-good image of the same product, picked
  from held-out normal images and analysed by the same model (`GET /api/reference/{product}`, cached in `data/media`).
- Glowing animated outlines and labels mark each defect region. Click a label and the camera flies to it.
- Controls: drag to orbit, scroll to zoom, right-drag or Shift-drag to pan, double-click to reset. Colour layer
  (photo / heat blend / heatmap), depth, heat opacity, light angle, markers, wireframe, auto-rotate, fullscreen,
  and save as PNG (the PNG has the 3D scene only, without the HTML labels).
- The *Inspect images* hero shows a live, auto-rotating 3D preview of the most recent defect.
- Plain WebGL2 with no libraries, so it works offline with nothing to install. Code: `frontend/js/viewer3d.js` (renderer
  and shaders) and `frontend/js/inspect3d.js` (section UI and hero). If WebGL2 is unavailable, a message appears and the
  2D section still works.

Each result shows: verdict and severity, heatmap overlay (opacity slider, region boxes, side-by-side view), anomaly
score, defect type with probabilities, similar historical cases, ranked root causes with evidence, corrective actions,
the agent trace, and an HTML/JSON report. Add machine ID, humidity, temperature or hours since maintenance under
*Process context* for a sharper root cause. *Confirm as actual cause* teaches retrieval for future cases.

### Products it knows, and anything else

**Trained products** (see the *Trained products* page, `docs/results/trained_products.md` / `.csv`):

| Dataset | Products | Licence |
|---|---|---|
| MVTec AD | bottle, cable, capsule, carpet, grid, hazelnut, leather, metal nut, pill, screw, tile, toothbrush, transistor, wood, zipper | CC BY-NC-SA 4.0 (non-commercial) |
| VisA (Amazon) | candles, capsules, cashew, chewing gum, fryum, macaroni 1 & 2, PCB 1-4, pipe fryum | CC BY 4.0 |
| MPDD (metal parts) | black / brown / white brackets, connector, metal plate, tubes | CC BY-NC-SA 4.0 (non-commercial) |
| BTAD | 3 industrial products | CC BY-SA 4.0 |
| Yours | anything you add on the *Add product* page | your photos |

**Any other part (zero-shot):** a photo that matches none of the trained products (or *Any other part* chosen in the
product list) is checked by CLIP ViT-B/16 against text descriptions of good and damaged parts (WinCLIP-style windows,
`backend/app/vision/zeroshot.py`). It still gets a heatmap, a likely defect type (crack, broken, rust, scratch, dent,
contamination, hole, missing part) and the root-cause / recommendation agents, and the result is clearly marked
**zero-shot, lower accuracy**. Measured accuracy: `docs/results/zero_shot_results.md`. For reliable results, add the product.
The CLIP weights are `weights/clip_vit_b16_openai.bin` (override with `AV_CLIP_WEIGHTS`).

**Add your own product:** photograph 10-50 good parts the same way (same distance, background, light), optionally a few
damaged ones, and upload them on *Add product*. A PatchCore model is trained on the GPU, calibrated (threshold from the
good photos, or tuned with your defective photos), and added to auto-detect without a restart. With 20+ good and 6+
defective photos, some are held out and the page shows the measured accuracy. Photos are kept in
`data/user_products/<name>/`, the model in `models/<name>/`.

## Test results (held-out images the models never saw)

**All 36 products** (`scripts/test_pipeline.py`, 582 held-out images, auto-detect choosing among all 36):

| Dataset | Products | Images | Product auto-detect | Good parts passed | Defects detected | Defect type correct |
|---|---|---|---|---|---|---|
| MVTec AD | 15 | 264 | 100% | 98% (44/45) | 94% (206/219) | 84% (170/203) |
| VisA | 12 | 249 | 100% | 86% (31/36) | 84% (178/213) | 64% (114/178) |
| MPDD | 6 | 51 | 100% | 100% (18/18) | 100% (33/33) | 85% (23/27) |
| BTAD | 3 | 18 | 100% | 100% (9/9) | 78% (7/9) | - (one defect class) |
| **All** | 36 | 582 | **100%** (582/582) | **94%** (102/108) | **89%** (424/474) | **75%** (307/408) |

All six agents completed on 582/582. Per-product held-out accuracy (larger test sets): *Trained products* page /
`docs/results/trained_products.md`. VisA is the hardest: its photos are large with small defects. 11 products whose
defects are small (capsules, cashew, fryum, macaroni 1, PCB 1/3/4, the black and white brackets, tubes, BTAD 02) were
retrained at 384 px instead of 256 px on 2026-12-14, which raised their held-out accuracy from 84% to 88% on average. Macaroni 2 (61%) is still the weakest product.

**Heat maps vs the datasets' hand-drawn defect outlines** (`scripts/check_heatmaps.py` -> `docs/results/heatmap_check.md`,
694 held-out defect photos): the hottest spot is on the real defect in 83%, a drawn mark covers the real defect in 85%,
and every photo judged defective gets at least one mark (before 2026-12-14, 21% of them showed none, because the verdict
and the outline use separately calibrated levels). A part that passes gets no defect marks; small defects get a box of at
least ~3% of the photo so they can be found.

**MVTec AD details** (first version, 15 products):

| Test | Result |
|---|---|
| Product auto-detection, 264 images, all 15 products | **100%** |
| Normal parts correctly passed | **98%** (44/45) |
| Defects detected | **94%** (206/219) |
| Defect type correct (when detected) | **84%** (170/203) |
| All six agents completed | **100%** (264/264) |
| Same images under JPEG, lighting ±20%, blur, half resolution, phone-style crop (420 runs) | product 100%, verdict 94% |
| Unrelated photos / noise rejected as unknown product | 15/15 |
| Time per image, all six agents (RTX 4050 laptop GPU) | ~0.33-0.4 s |
| Website batch of all 58 demo samples (auto-detect) | 56/58 correct verdicts, 26 s; missed 1 cable swap, 1 false alarm on a good capsule |

Per-product model accuracy: mean image AUROC 0.979, pixel AUROC 0.979 (`docs/results/metrics_mvtec_ad.md`).
Full tables: `docs/results/test_results.md`, `docs/results/robustness_results.md`.

Known weak spots: strong JPEG compression can push borderline *good* capsules, pills and toothbrushes just over the
threshold (false alarm, the safe direction); faint grid glue and some screw thread defects are missed. The
unknown-product threshold (0.945) was set from the same 15 unrelated images it is tested on (all products ≥ 0.956,
unrelated ≤ 0.936), so treat that 15/15 as indicative. It can be changed with `AV_MIN_PRODUCT_SIMILARITY` in `.env`.

## Project layout (folder map)

Everything lives in one folder. `models/`, `datasets/`, `weights/`, `data/` and `sample_images/` are created on your computer; they are not in this repository.

```
Image-Based Anomaly Detection & Root Cause Agent/
├── start.bat, run.ps1        start the app (double-click start.bat) → http://127.0.0.1:8000
├── requirements.txt          Python packages
├── .env.example              optional settings (copy to .env); every default is a path inside this folder
├── .gitignore                keeps datasets/, weights/, data/, .venv/ and caches out of git
├── README.md                 this file
│
├── backend/                  Python server
│   ├── app/
│   │   ├── main.py           FastAPI: REST API + serves the website
│   │   ├── services.py       runs the six-agent workflow on an image and saves the inspection
│   │   ├── products.py       trained-products inventory + "Add product" training jobs
│   │   ├── agents/           the six agents, LangGraph wiring (graph.py), root-cause knowledge base
│   │   ├── vision/           engine.py (PatchCore models, product recogniser, heatmaps),
│   │   │                     zeroshot.py (CLIP mode for unknown parts), vector_store.py (FAISS)
│   │   └── core/             config.py (settings), paths.py (where models/datasets are), database
│   └── anomaly_vision/       PatchCore, feature extractor, defect classifier, heatmap utilities
│
├── frontend/                 the website: index.html, css/, js/ (one file per page; viewer3d.js + inspect3d.js = 3D view)
│
├── models/                   trained models, one folder per product (memory bank, classifier, calibration, split)
│   ├── mvtec_ad/             15 products (bottle … zipper)
│   ├── visa/                 12 products (candle … pipe_fryum)
│   ├── mpdd/                 6 metal parts (bracket_black … tubes)
│   ├── btad/                 3 products (btad_01 … btad_03)
│   ├── user/                 products you add on the "Add product" page (created when needed)
│   └── zero_shot/            calibration.json for the CLIP mode
│
├── datasets/                 training/test photos, MVTec layout: <product>/train/good, test/<defect>, ground_truth/
│   ├── mvtec_ad/             MVTec AD  (5.3k photos)
│   ├── visa/                 VisA      (converted)
│   ├── mpdd/                 MPDD      (converted)
│   └── btad/                 BTAD      (converted)
│
├── weights/                  pretrained network weights (no internet needed)
│   ├── wide_resnet50_racm-8234f177.pth   PatchCore backbone
│   └── clip_vit_b16_openai.bin           CLIP ViT-B/16 for zero-shot mode
│
├── data/                     created at runtime – your own data
│   ├── anomaly.db            inspection history (SQLite)
│   ├── media/                uploaded images, heatmaps, overlays of each inspection
│   ├── reports/              generated inspection reports
│   ├── user_products/        good photos of products you added
│   └── category_prototypes.npz   product-recogniser cache
│
├── sample_images/            demo images used by the "Try a sample" buttons
├── scripts/                  training, evaluation and test scripts (see below)
├── tests/test_app.py         pytest suite (≈15 s)
├── docs/
│   ├── results/              accuracy numbers: metrics_*.json, test_results.md, robustness_results.md,
│   │                         zero_shot_results.md, trained_products.md/.csv
│   ├── sample_images/        sample photos per dataset/product + contact sheets to try by hand
│   └── images/               the picture in this README
```

**Scripts**

```
scripts/
  train_mvtec.py / evaluate_mvtec.py   train / evaluate the 15 MVTec AD models   -> models/mvtec_ad, docs/results/metrics_mvtec_ad.json
  prepare_datasets.py                  converts VisA / MPDD / BTAD downloads to the MVTec layout -> datasets/<name>
  train_extra.py                       trains + evaluates one extra dataset      -> models/<dataset>, docs/results/metrics_<dataset>.json
  eval_zero_shot.py                    calibrates + measures the zero-shot mode -> models/zero_shot, docs/results/zero_shot_results.md
  test_pipeline.py                     end-to-end accuracy test (all products)   -> docs/results/test_results.md
  test_robustness.py                   photo-condition + unknown-image test      -> docs/results/robustness_results.md
  test_add_product.py                  trains, uses and deletes a test product
  make_samples.py                      sample photos + contact sheets            -> docs/sample_images, docs/results/trained_products.*
  seed_history.py                      fills the history database (simulated process metadata, marked "seed")
  prepare_samples.py                   copies held-out demo images               -> sample_images/
```

**Where each output goes**

| You do | It is saved in |
|---|---|
| Inspect an image on the website | `data/anomaly.db` (record), `data/media/` (image, heatmap, overlay) |
| Download a report | `data/reports/` |
| Add a product | `models/user/<name>/` (model), `data/user_products/<name>/` (photos) |
| Run a test or evaluation script | `docs/results/` |
| Make sample sheets | `docs/sample_images/` |

## API

Interactive docs at http://localhost:8000/docs. Main endpoints: `GET /api/reference/{product}` (good reference for 3D), `POST /api/analyze` (multipart `file` or `sample`,
`category`=auto|product, optional metadata), `GET /api/inspections`, `GET /api/inspections/{id}`,
`POST /api/inspections/{id}/feedback`, `GET /api/stats`, `GET /api/categories`, `GET /api/health`,
`GET /api/products/inventory` (trained products and counts), `POST /api/products` (multipart `name`, `good[]`,
optional `defective[]`, `defect_type`; starts training), `GET /api/products/jobs/{id}` (progress),
`DELETE /api/products/{name}` (user-added only). `category=zero_shot` on `/api/analyze` forces the any-part mode.

## Notes

- Seeded history uses real MVTec training-split images, but its machine, shift, temperature and humidity values are
  simulated for the demo; those rows are marked *seed* and can be hidden on the dashboard and in history.
- MVTec AD models were trained with `scripts/train_mvtec.py` on `datasets/mvtec_ad`. VisA, MPDD and BTAD are in
  `datasets/visa`, `datasets/mpdd`, `datasets/btad` (converted to the same layout) and were
  trained with `scripts/train_extra.py`; their memory banks use up to 300 normal photos per product (360 for BTAD 02).
  `--image-size 384` is used for the products listed under Test results. After retraining a product, run
  `scripts/reembed_history.py <product>` so similar-case search compares like with like.
- MVTec AD and MPDD are licensed for non-commercial use only; VisA (CC BY 4.0) and BTAD (CC BY-SA 4.0) allow
  commercial use with attribution.
