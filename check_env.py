"""Check the installed runtime dependencies used by this project."""

from importlib import import_module
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PACKAGES = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scikit-learn", "sklearn"),
    ("scipy", "scipy"),
    ("tensorflow", "tensorflow"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("plotly", "plotly"),
    ("streamlit", "streamlit"),
    ("joblib", "joblib"),
)

failed = False
print("Environment check")
for package, module_name in PACKAGES:
    try:
        module = import_module(module_name)
        version = getattr(module, "__version__", "unknown")
        print(f"[OK]   {package:<14} {version}")
    except Exception as exc:
        failed = True
        print(f"[FAIL] {package:<14} {type(exc).__name__}: {exc}")

raise SystemExit(1 if failed else 0)
