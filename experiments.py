"""Register and replay an observed forecasting experiment."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OBSERVED = ROOT / "results" / "observed"
REGISTRY = ROOT / "results" / "experiments"
ARTIFACTS = ("manifest.json", "features.csv", "comparison.csv", "predictions.csv", "validation_trials.csv")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(entry, output):
    manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    subprocess.run([
        sys.executable, "-B", str(ROOT / "run_pilot.py"),
        "--features", str(entry / "input.csv"),
        "--train-end", config["train_end"],
        "--validation-end", config["validation_end"],
        "--output", str(output),
    ], check=True)
    for name in ARTIFACTS:
        if digest(output / name) != digest(entry / name):
            raise ValueError(f"Replay differs from the registered {name}")


def register(results):
    REGISTRY.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=REGISTRY) as work:
        work = Path(work)
        entry = work / "entry"
        entry.mkdir()
        shutil.copyfile(ROOT / "data" / "real" / "features.csv", entry / "input.csv")
        for name in ARTIFACTS:
            shutil.copyfile(results / name, entry / name)
        signature = "".join(digest(entry / name) for name in ("input.csv", *ARTIFACTS))
        experiment_id = hashlib.sha256(signature.encode("ascii")).hexdigest()[:16]
        replay(entry, work / "replay")
        target = REGISTRY / experiment_id
        if not target.exists():
            entry.rename(target)
        print(f"Experiment ID: {experiment_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "list", "replay"))
    parser.add_argument("experiment_id", nargs="?")
    parser.add_argument("--results", type=Path, default=OBSERVED, help="output folder to register")
    args = parser.parse_args()
    if args.action == "register":
        register(args.results)
    elif args.action == "list":
        if REGISTRY.exists():
            for entry in sorted(REGISTRY.glob("*/manifest.json")):
                print(entry.parent.name)
    else:
        experiment_id = args.experiment_id or ""
        if len(experiment_id) != 16 or any(char not in "0123456789abcdef" for char in experiment_id):
            parser.error("Provide a valid 16-character experiment ID")
        entry = REGISTRY / experiment_id
        if not entry.is_dir():
            parser.error("Experiment ID not found")
        with tempfile.TemporaryDirectory() as directory:
            replay(entry, Path(directory))
        print(f"Verified: {experiment_id}")


if __name__ == "__main__":
    main()
