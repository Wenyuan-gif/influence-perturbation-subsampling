"""Run one manuscript simulation case with its original seed and execution settings."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "simulation"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["conditional","unconditional","smoke"])
    parser.add_argument("case", type=int, choices=range(1,13), nargs="?")
    args = parser.parse_args()
    if (args.mode == "smoke") != (args.case is None):
        parser.error("Use smoke alone, or supply a mode and a case number.")
    import scipy.special  # Use the numerical backend recorded for the study.
    key = "smoke" if args.mode=="smoke" else f"{args.mode}{args.case:02}"
    config = ROOT / "configs" / (key + ".json")
    cfg = json.loads(config.read_text())
    driver = "run_parallel.py" if cfg["workers"]>1 else "run_all.py"
    subprocess.run([sys.executable, str(ROOT/driver), str(config)], cwd=ROOT, check=True)
    print("Result archive:", ROOT/"results"/cfg["stage"]/"share_results.zip")
