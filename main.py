"""Run all four original workflows independently, in sequence."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for name in ("logistic_regression", "knn", "decision_tree", "svm"):
        print(f"\nRunning {name}...", flush=True)
        subprocess.run([sys.executable, str(root / (name + ".py"))], cwd=root, check=True)
