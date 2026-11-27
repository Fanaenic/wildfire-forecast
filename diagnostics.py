"""Explain the registered forecast and monitor errors on the archived test."""

import json
from math import factorial
from pathlib import Path

import numpy as np

from build_dashboard import rows
from run_pilot import metrics, nearest_neighbors, predict, standardized_features


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "observed"


def matrix(records, columns):
    return np.array([[float(row[key] or "nan") for key in columns] for row in records])


def local_explanation(model, parameter, train, target, query, columns, records):
    base = np.nanmedian(train, axis=0)
    size = len(columns)
    masks = np.arange(2**size)
    included = (masks[:, None] & (1 << np.arange(size))) != 0
    scenarios = np.where(included, query, base)
    values = predict(model, parameter, train, target, scenarios)
    contributions = []
    for i, name in enumerate(columns):
        change = 0.0
        for subset in masks[~included[:, i]]:
            length = int(subset).bit_count()
            weight = factorial(length) * factorial(size - length - 1) / factorial(size)
            change += weight * (values[subset | (1 << i)] - values[subset])
        contributions.append({"feature": name, "contribution": change})
    neighbors = []
    if model == "knn":
        scaled, point = standardized_features(train, query)
        indices, distances = nearest_neighbors(scaled, point, parameter)
        neighbors = [
            {"date": records[i]["date"], "actual": int(target[i]), "distance": distance}
            for i, distance in zip(indices[0], distances[0])
        ]
    return {
        "baseline": values[0], "prediction": values[-1], "contributions": contributions,
        "neighbors": neighbors,
    }


def analysis(manifest):
    columns = manifest["features"]
    model = manifest["selected_model"]
    comparison = rows(OUTPUT / "comparison.csv")
    winner = next(row for row in comparison if row["model"] == model)
    parameter = ({"knn": int, "ridge": float}[model](winner["parameter"])
                 if model != "naive" else None)
    features = rows(OUTPUT / "features.csv")
    before = manifest["config"]["validation_end"]
    history = [row for row in features if row["date"] <= before]
    test = [row for row in features if row["date"] > before]
    train, evaluation = matrix(history, columns), matrix(test, columns)
    target = matrix(history, ["active_hotspots"]).ravel()
    actual = matrix(test, ["active_hotspots"]).ravel()
    reference_mae = metrics(actual, predict(model, parameter, train, target, evaluation))["mae"]
    rng = np.random.default_rng(manifest["config"]["seed"])
    importance = []
    for i, name in enumerate(columns):
        changes = []
        for _ in range(8):
            shuffled = evaluation.copy()
            shuffled[:, i] = rng.permutation(shuffled[:, i])
            changes.append(metrics(actual, predict(model, parameter, train, target, shuffled))["mae"] - reference_mae)
        if model == "naive":
            ablation = None
        else:
            keep = np.arange(len(columns)) != i
            without = predict(model, parameter, train[:, keep], target, evaluation[:, keep])
            ablation = metrics(actual, without)["mae"] - reference_mae
        importance.append({"feature": name, "permutation": float(np.mean(changes)), "ablation": ablation})
    shifts = []
    for i, name in enumerate(columns):
        a, b = train[:, i], evaluation[:, i]
        scale = np.nanstd(a)
        shift = abs(np.nanmean(b) - np.nanmean(a)) / scale if scale > 0 else None
        missing = float(np.isnan(b).mean() - np.isnan(a).mean())
        shifts.append({
            "feature": name, "standardized_mean_shift": shift,
            "missing_rate_change": missing, "flag": bool((shift is not None and shift >= 1) or abs(missing) >= .10),
        })
    predictions = rows(OUTPUT / "predictions.csv")
    windows = []
    for end in range(30, len(predictions) + 1, 30):
        block = predictions[end - 30:end]
        truth = matrix(block, ["active_hotspots"]).ravel()
        mae = metrics(truth, matrix(block, [model]).ravel())["mae"]
        naive = metrics(truth, matrix(block, ["naive"]).ravel())["mae"]
        windows.append({"start": block[0]["date"], "end": block[-1]["date"], "mae": mae, "naive_mae": naive})
    next_day = manifest["next_day_forecast"]
    explanation = None
    if next_day:
        query = next(row for row in rows(ROOT / "data/real/features.csv") if row["date"] == next_day["date"])
        all_target = matrix(features, ["active_hotspots"]).ravel()
        explanation = local_explanation(model, parameter, matrix(features, columns), all_target,
                                        matrix([query], columns), columns, features)
        explanation["date"] = next_day["date"]
        if not np.isclose(explanation["prediction"], next_day["expected_hotspots"]):
            raise ValueError("Explanation inputs differ from the recorded forecast")
    return {"model": model, "importance": importance, "local": explanation,
            "drift": shifts, "windows": windows,
            "review": any(all(w["mae"] > w["naive_mae"] for w in windows[i:i+2])
                          for i in range(len(windows) - 1))}


if __name__ == "__main__":
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    result = analysis(manifest)
    (OUTPUT / "diagnostics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
