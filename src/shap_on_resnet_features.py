"""Compatibility notice. The former global-file pipeline is archived in Git history."""
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print("Retired script. Use the grouped evaluation from the repository root.")
    print(f'"{sys.executable}" "{root / "run.py"}"')
    print("For existing results, use streamlit run app.py")
