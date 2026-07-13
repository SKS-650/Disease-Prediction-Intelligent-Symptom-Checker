"""Verify all project src modules import without error."""
import sys
sys.path.insert(0, r"d:\1Engineering\6th sem\ML\Case_Study")

modules = [
    ("src.utils",         "PROJECT_INFO, RANDOM_STATE"),
    ("src.preprocessing", "run_preprocessing"),
    ("src.train_rf",      "train_random_forest"),
    ("src.train_mlp",     "train_mlp"),
    ("src.evaluate",      "compute_metrics"),
    ("src.inference",     "predict"),
    ("src.visualization", "plot_disease_distribution"),
    ("src.disease_info",  "get_disease_info"),
]

all_ok = True
for mod, symbols in modules:
    try:
        __import__(mod)
        print(f"  ✅ {mod}")
    except Exception as e:
        print(f"  ❌ {mod}  —  {e}")
        all_ok = False

print()
if all_ok:
    print("✅ All project modules import successfully!")
else:
    print("❌ Some modules failed — see above.")
