"""Verify that the project's Python modules import in the current environment."""

import importlib
from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULES = (
    "src.utils",
    "src.preprocessing",
    "src.train_rf",
    "src.train_mlp",
    "src.evaluate",
    "src.inference",
    "src.visualization",
    "src.disease_info",
)

failed = False
for module_name in MODULES:
    try:
        importlib.import_module(module_name)
        print(f"[OK]   {module_name}")
    except Exception as exc:
        failed = True
        print(f"[FAIL] {module_name}: {type(exc).__name__}: {exc}")

raise SystemExit(1 if failed else 0)
