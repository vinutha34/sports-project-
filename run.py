"""
run.py – One-shot setup runner
===============================
Run this once to:
  1. Generate the synthetic IPL dataset
  2. Train all ML models and save analysis plots
  3. Launch the Streamlit dashboard

Usage:
    python run.py
"""
import subprocess, sys, os

PYTHON = sys.executable

def step(label: str, cmd: list):
    print(f"\n{'='*60}\n  {label}\n{'='*60}")
    result = subprocess.run([PYTHON] + cmd)
    if result.returncode != 0:
        print(f"  ERROR: step failed (exit code {result.returncode})")
        sys.exit(result.returncode)
    print(f"  ✓ {label} done")

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    step("Install dependencies",  ["-m", "pip", "install", "-r", "requirements.txt", "-q"])
    step("Generate IPL dataset",  ["generate_data.py"])
    step("Run analysis & plots",  ["analysis.py"])
    step("Train ML models",       ["prediction.py"])

    print("\n" + "="*60)
    print("  Launching dashboard …  Ctrl+C to stop")
    print("="*60 + "\n")
    subprocess.run([PYTHON, "-m", "streamlit", "run", "dashboard.py"])
