"""Run after setup: python check_env.py"""
import importlib, sys, os

print(f"Python {sys.version.split()[0]}")
if sys.version_info < (3, 10):
    print("  ! Python 3.10+ recommended")

pkgs = ["pandas", "numpy", "pyarrow", "requests", "yfinance", "fredapi", "dotenv",
        "sentence_transformers", "chromadb", "google.genai", "fastapi", "uvicorn",
        "streamlit", "pydantic", "pytest"]
bad = []
for p in pkgs:
    try:
        m = importlib.import_module(p)
        print(f"  ok  {p} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"  MISSING  {p}: {e}")
        bad.append(p)

from dotenv import load_dotenv
load_dotenv()
for k in ["FRED_API_KEY", "GEMINI_API_KEY"]:
    v = os.getenv(k)
    print(f"  {'ok ' if v and 'your_' not in v else 'SET '} {k}")

print("\nAll packages importable." if not bad else f"\nFix: pip install {' '.join(bad)}")
