"""Quick environment check — run once to verify all packages are installed."""
packages = [
    ("numpy",           "numpy"),
    ("pandas",          "pandas"),
    ("scipy",           "scipy"),
    ("scikit-learn",    "sklearn"),
    ("tensorflow",      "tensorflow"),
    ("keras",           "keras"),
    ("matplotlib",      "matplotlib"),
    ("seaborn",         "seaborn"),
    ("plotly",          "plotly"),
    ("altair",          "altair"),
    ("streamlit",       "streamlit"),
    ("joblib",          "joblib"),
    ("tqdm",            "tqdm"),
    ("openpyxl",        "openpyxl"),
    ("xlsxwriter",      "xlsxwriter"),
    ("imbalanced-learn","imblearn"),
    ("requests",        "requests"),
    ("python-dotenv",   "dotenv"),
]

ok = []
fail = []
for name, mod in packages:
    try:
        m = __import__(mod)
        ver = getattr(m, "__version__", "?")
        ok.append(f"  ✅ {name:<22} {ver}")
    except ImportError as e:
        fail.append(f"  ❌ {name:<22} MISSING — {e}")

print("\n" + "="*50)
print("  ENVIRONMENT CHECK")
print("="*50)
for line in ok:
    print(line)
if fail:
    print("\nFAILED:")
    for line in fail:
        print(line)
else:
    print("\n✅ All packages installed successfully!")
print("="*50)
