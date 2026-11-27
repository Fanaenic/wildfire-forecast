"""Build a standalone HTML dashboard from the observed experiment."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "observed"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize_errors(predictions, model):
    groups = defaultdict(list)
    largest = []
    for row in predictions:
        actual, forecast = int(row["active_hotspots"]), float(row[model])
        error = abs(actual - forecast)
        groups[row["date"][:7]].append(error)
        largest.append({"date": row["date"], "actual": actual, "forecast": forecast, "error": error})
    monthly = [
        {"month": month, "days": len(errors), "mae": sum(errors) / len(errors),
         "rmse": math.sqrt(sum(error**2 for error in errors) / len(errors))}
        for month, errors in sorted(groups.items())
    ]
    return monthly, sorted(largest, key=lambda row: row["error"], reverse=True)[:3]


def saved_experiments():
    experiments = []
    for path in sorted((ROOT / "results" / "experiments").glob("*/manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        model = manifest["selected_model"]
        comparison = rows(path.with_name("comparison.csv"))
        experiments.append({
            "id": path.parent.name, "model": model, "config": manifest["config"],
            "sizes": manifest["split_sizes"],
            "result": next(row for row in comparison if row["model"] == model),
            "trials": rows(path.with_name("validation_trials.csv")),
        })
    return experiments


def main():
    manifest = json.loads((RESULTS / "manifest.json").read_text(encoding="utf-8"))
    forecast = manifest["next_day_forecast"]
    coverage = None
    verified = None
    if forecast:
        source = ROOT / "data" / "real" / "features.csv"
        if source.exists():
            coverage = next(
                (row.get("observed_previous_7") for row in rows(source)
                 if row["date"] == forecast["date"]), None,
            )
        verification = ROOT / "data" / f"verification-{forecast['date']}" / "features.csv"
        if verification.exists():
            verified = next(
                (int(row["active_hotspots"]) for row in rows(verification)
                 if row["date"] == forecast["date"] and row["active_hotspots"]),
                None,
            )
    predictions = rows(RESULTS / "predictions.csv")
    monthly, largest = summarize_errors(predictions, manifest["selected_model"])
    diagnostics = RESULTS / "diagnostics.json"
    data = {
        "manifest": manifest,
        "comparison": rows(RESULTS / "comparison.csv"),
        "predictions": predictions,
        "coverage": coverage,
        "verified": verified,
        "monthly": monthly,
        "largest": largest,
        "experiments": saved_experiments(),
        "diagnostics": json.loads(diagnostics.read_text(encoding="utf-8")) if diagnostics.exists() else None,
    }
    template = (ROOT / "dashboard.html").read_text(encoding="utf-8")
    output = RESULTS / "dashboard.html"
    output.write_text(
        template.replace("__DASHBOARD_DATA__", json.dumps(data).replace("<", r"\u003c")),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
