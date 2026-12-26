"""Where trained models and dataset images live.

models/<group>/<product>/   one folder per trained product, grouped by where its training data came from:
    mvtec_ad/  visa/  mpdd/  btad/  user/  (user = added on the "Add product" page)
The product's name (its folder name) is unique across groups, e.g. bottle, visa_pcb1, mpdd_tubes.

Image paths stored in models/*/*/train_info.json are relative to the project folder
("datasets/visa/pcb1/test/bent/012.jpg", "data/user_products/bolt/good/003.png"); the first
MVTec AD models stored "..\\mvtec\\<product>\\..." which resolves to datasets/mvtec_ad/<product>/...
"""
from __future__ import annotations

from pathlib import Path

from .config import PROJECT_ROOT, settings

GROUPS = {"MVTec AD": "mvtec_ad", "VisA": "visa", "MPDD": "mpdd", "BTAD": "btad", "User-added": "user"}


def model_dirs() -> dict[str, Path]:
    """product name -> its model folder, for every trained product."""
    root = settings.models_dir
    out: dict[str, Path] = {}
    if root.exists():
        for p in sorted(root.glob("*/*/patchcore.json")) + sorted(root.glob("*/patchcore.json")):
            out.setdefault(p.parent.name, p.parent)
    return out


def model_dir(category: str, group: str | None = None) -> Path:
    """Folder of an existing product, or where a new one in `group` goes."""
    d = model_dirs().get(category)
    if d is not None:
        return d
    return settings.models_dir / (group or "user") / category


def resolve_data_path(p: str | Path) -> Path:
    s = str(p)
    q = Path(s)
    if q.is_absolute():
        return q
    parts = Path(s.replace("\\", "/")).parts
    if "mvtec" in parts:  # first MVTec AD models: ..\mvtec\<product>\...
        return settings.dataset_dir.joinpath(*parts[parts.index("mvtec") + 1:])
    return PROJECT_ROOT / Path(*parts)


def to_project_relative(p: str | Path) -> str:
    """Store paths inside the project relative to it, so the folder can be moved or copied."""
    q = Path(p).resolve()
    try:
        return q.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(q)
