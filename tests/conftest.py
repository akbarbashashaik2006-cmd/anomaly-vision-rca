"""Make the tests work in a fresh copy: create the empty database, and skip the tests that need the
trained models or the demo photos when they are not here (see README)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import settings  # noqa: E402
from app.core.database import init_db  # noqa: E402

settings.ensure_dirs()
init_db()

HAS_MODELS = any(settings.models_dir.glob("*/*/patchcore.json"))
HAS_SAMPLES = settings.samples_dir.is_dir() and any(settings.samples_dir.iterdir())


def pytest_collection_modifyitems(items):
    for item in items:
        if not HAS_MODELS and item.path.name == "test_app.py":
            item.add_marker(pytest.mark.skip(reason="needs the trained models in models/ (see README)"))
        if not HAS_SAMPLES and item.name == "test_analyze_does_not_block_other_requests":
            item.add_marker(pytest.mark.skip(reason="needs a demo photo in sample_images/ (see README)"))
