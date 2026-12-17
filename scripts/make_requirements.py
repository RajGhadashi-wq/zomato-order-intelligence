"""Write requirements.txt with the exact versions (taken from this environment) of every package that the code imports.
Run once from the repository root: python scripts/make_requirements.py"""
from importlib.metadata import PackageNotFoundError, version

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "shap", "joblib", "torch",
            "transformers", "sentence-transformers", "chromadb", "fastapi", "uvicorn", "httpx", "pydantic"]

lines = ["# Python 3.12. Exact versions of the packages that the code imports.",
         "# CPU build of PyTorch from the PyTorch index (keeps the Linux image small):",
         "--extra-index-url https://download.pytorch.org/whl/cpu"]
for name in PACKAGES:
    try:
        lines.append(f"{name}=={version(name).split('+')[0]}")
    except PackageNotFoundError:
        raise SystemExit(f"{name} is not installed in this environment")
with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))