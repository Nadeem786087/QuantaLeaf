"""Compatibility entry point for the split-safe comparison. Run from the repository root."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "compare_clean.py"), "--quantum"], cwd=root, check=True)
