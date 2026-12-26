"""Central settings. Every value can be overridden with an environment variable
(or a line in the project's .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _load_dotenv() -> None:
    env = PROJECT_ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"'))


_load_dotenv()


def _path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


def _default_backbone() -> str:
    for p in (PROJECT_ROOT / "weights" / "wide_resnet50_racm-8234f177.pth",
              Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "wide_resnet50_racm-8234f177.pth"):
        if p.exists():
            return str(p)
    return ""  # timm downloads it on first use


@dataclass
class Settings:
    app_name: str = "AnomalyVision RCA"
    version: str = "1.0.0"
    models_dir: Path = field(default_factory=lambda: _path("AV_MODELS_DIR", PROJECT_ROOT / "models"))
    data_dir: Path = field(default_factory=lambda: _path("AV_DATA_DIR", PROJECT_ROOT / "data"))
    datasets_dir: Path = field(default_factory=lambda: _path("AV_DATASETS_DIR", PROJECT_ROOT / "datasets"))
    # MVTec AD (the first 15 products); VisA / MPDD / BTAD sit next to it in datasets/
    dataset_dir: Path = field(default_factory=lambda: _path("AV_DATASET_DIR", PROJECT_ROOT / "datasets" / "mvtec_ad"))
    weights_dir: Path = PROJECT_ROOT / "weights"
    results_dir: Path = PROJECT_ROOT / "docs" / "results"   # accuracy tables written by scripts/
    clip_weights: Path = field(default_factory=lambda: _path("AV_CLIP_WEIGHTS", PROJECT_ROOT / "weights" / "clip_vit_b16_openai.bin"))
    samples_dir: Path = field(default_factory=lambda: _path("AV_SAMPLES_DIR", PROJECT_ROOT / "sample_images"))
    frontend_dir: Path = PROJECT_ROOT / "frontend"
    backbone_weights: str = field(default_factory=lambda: os.environ.get("AV_BACKBONE_WEIGHTS") or _default_backbone())
    # SQLite by default; set DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/anomaly for PostgreSQL.
    database_url: str = field(default_factory=lambda: os.environ.get("DATABASE_URL", ""))
    max_upload_mb: int = int(os.environ.get("AV_MAX_UPLOAD_MB", "15"))
    similar_k: int = int(os.environ.get("AV_SIMILAR_K", "5"))
    # Auto-detect rejects an image whose best cosine similarity to every known product is below this
    # (photo of something the system was never trained on). Measured: held-out product images under
    # lighting/JPEG/blur/crop changes >= 0.956, unrelated photos <= 0.936 (scripts/test_robustness.py).
    min_product_similarity: float = float(os.environ.get("AV_MIN_PRODUCT_SIMILARITY", "0.945"))

    def __post_init__(self) -> None:
        if not self.database_url:
            self.database_url = f"sqlite:///{(self.data_dir / 'anomaly.db').as_posix()}"
        if self.backbone_weights:
            os.environ.setdefault("AV_BACKBONE_WEIGHTS", self.backbone_weights)

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.media_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
