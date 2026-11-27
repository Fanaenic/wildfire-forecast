"""Evaluate wildfire forecasts on simulated or collected daily observations."""

import argparse
import csv
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from wildfire import count_hotspots, features_for_day


ROOT = Path(__file__).resolve().parent
FEATURES = ["month", "day_of_year", "lag_1", "lag_7", "mean_previous_7", "temp_lag_1"]


def simulate(config):
    rng = np.random.default_rng(config["seed"])
    start = date.fromisoformat(config["start"])
    counts, temperatures = {}, {}
    for offset in range(config["days"]):
        day = start + timedelta(days=offset)
        temperature = 10 + 16 * np.cos(2 * np.pi * (offset - 190) / 365.25)
        temperature += rng.normal(0, 3)
        previous_count = counts.get(day - timedelta(days=1), 0)
        count = rng.poisson(np.exp((temperature - 12) / 12) + 0.4 * previous_count)
        points = []
        for index in range(count):
            latitude = 55 + index * 0.03
            points.extend([(latitude, 90), (latitude + 0.001, 90.001)])
        temperatures[day] = temperature
        counts[day] = count_hotspots(points, config["cluster_radius_km"])

    rows = []
    for day in counts:
        if (day - start).days < 7:
            continue
        row = features_for_day(day, counts)
        row["temp_lag_1"] = temperatures[day - timedelta(days=1)]
        row["active_hotspots"] = counts[day]
        rows.append(row)
    return rows


def standardized_features(x_train, x_eval):
    if np.isnan(x_train).any() or np.isnan(x_eval).any():
        usable = ~np.isnan(x_train).all(axis=0)
        x_train, x_eval = x_train[:, usable], x_eval[:, usable]
        medians = np.nanmedian(x_train, axis=0)
        x_train = np.where(np.isnan(x_train), medians, x_train)
        x_eval = np.where(np.isnan(x_eval), medians, x_eval)
    center = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1
    return (x_train - center) / scale, (x_eval - center) / scale


def predict(model, parameter, x_train, y_train, x_eval):
    if model == "naive":
        return x_eval[:, FEATURES.index("lag_1")]
    train, evaluate = standardized_features(x_train, x_eval)
    if model == "ridge":
        penalty = parameter * np.eye(train.shape[1])
        weights = np.linalg.solve(train.T @ train + penalty, train.T @ (y_train - y_train.mean()))
        return np.maximum(0, y_train.mean() + evaluate @ weights)
    indices, _ = nearest_neighbors(train, evaluate, parameter)
    return y_train[indices].mean(axis=1)


def nearest_neighbors(train, evaluate, count):
    distances = ((evaluate[:, None, :] - train[None, :, :]) ** 2).sum(axis=2)
    indices = np.argsort(distances, axis=1, kind="stable")[:, :count]
    return indices, np.sqrt(np.take_along_axis(distances, indices, axis=1))


def metrics(actual, forecast):
    errors = actual - forecast
    return {"mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.mean(errors**2)))}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, help="Daily CSV from collect_data.py")
    parser.add_argument("--train-end", type=date.fromisoformat)
    parser.add_argument("--validation-end", type=date.fromisoformat)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    next_day = None
    feature_columns = FEATURES
    if args.features:
        feature_columns = [*FEATURES, "observed_previous_7"]
        if not args.train_end or not args.validation_end or args.train_end >= args.validation_end:
            parser.error("Collected data require ordered --train-end and --validation-end dates")
        config["train_end"] = args.train_end.isoformat()
        config["validation_end"] = args.validation_end.isoformat()
        with args.features.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"date", "active_hotspots", *feature_columns} <= set(reader.fieldnames or []):
                parser.error("Rebuild the collected CSV to include all current feature columns")
            raw = sorted(reader, key=lambda row: date.fromisoformat(row["date"]))
        if len({row["date"] for row in raw}) != len(raw):
            parser.error("Input CSV contains repeated dates")
        rows = []
        for row in raw:
            values = {key: float(row[key]) if row[key] else np.nan for key in feature_columns}
            if not np.isfinite(values["lag_1"]) or np.isinf(list(values.values())).any():
                continue
            if row["active_hotspots"]:
                actual = float(row["active_hotspots"])
                if not np.isfinite(actual) or actual < 0 or not actual.is_integer():
                    parser.error("The active_hotspots column must contain nonnegative counts")
                rows.append({"date": row["date"], **values, "active_hotspots": int(actual)})
            elif row is raw[-1]:
                next_day = {"date": row["date"], **values}
        if not rows:
            parser.error("No labeled days with a known previous-day count")
        output = args.output or ROOT / "results" / "observed"
    else:
        rows = simulate(config)
        output = args.output or ROOT / "results" / "pilot"
    x = np.array([[row[key] for key in feature_columns] for row in rows])
    y = np.array([row["active_hotspots"] for row in rows])
    dates = np.array([row["date"] for row in rows])
    train = dates <= config["train_end"]
    before_test = dates <= config["validation_end"]
    validation = before_test & ~train
    test = ~before_test
    if not all(mask.any() for mask in (train, validation, test)):
        raise ValueError("Configure three nonempty chronological splits")

    trials, comparison = [], []
    predictions = [
        {"date": day, "active_hotspots": actual} for day, actual in zip(dates[test], y[test])
    ]
    for model, parameters in (
        ("naive", [None]), ("ridge", config["ridge_alpha"]), ("knn", config["neighbors"])
    ):
        candidates = []
        for parameter in parameters:
            forecast = predict(model, parameter, x[train], y[train], x[validation])
            candidates.append({"model": model, "parameter": parameter, **metrics(y[validation], forecast)})
        trials.extend(candidates)
        best = min(candidates, key=lambda trial: trial["mae"])
        forecast = predict(model, best["parameter"], x[before_test], y[before_test], x[test])
        comparison.append({
            "model": model, "parameter": best["parameter"], "validation_mae": best["mae"],
            **metrics(y[test], forecast),
        })
        for row, value in zip(predictions, forecast):
            row[model] = value
    for result in comparison:
        result["mae_gain_vs_naive"] = comparison[0]["mae"] - result["mae"]

    winner = min(comparison, key=lambda result: result["validation_mae"])
    next_forecast = None
    if next_day:
        forecast = predict(
            winner["model"], winner["parameter"], x, y,
            np.array([[next_day[key] for key in feature_columns]]),
        )
        next_forecast = {"date": next_day["date"], "expected_hotspots": float(forecast[0])}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "features.csv", rows)
    write_csv(output / "validation_trials.csv", trials)
    write_csv(output / "comparison.csv", comparison)
    write_csv(output / "predictions.csv", predictions)
    manifest = {
        "data": "provided_csv" if args.features else "synthetic",
        "config": config,
        "numpy_version": np.__version__,
        "features": feature_columns,
        "split_sizes": {"train": int(train.sum()), "validation": int(validation.sum()), "test": int(test.sum())},
        "features_sha256": hashlib.sha256((output / "features.csv").read_bytes()).hexdigest(),
        "selected_model": winner["model"],
    }
    if args.features:
        manifest["input_rows"] = len(raw)
        manifest["excluded_rows"] = len(raw) - len(rows)
        manifest["next_day_forecast"] = next_forecast
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for result in comparison:
        print(f'{result["model"]:5} MAE={result["mae"]:.3f} RMSE={result["rmse"]:.3f}')


if __name__ == "__main__":
    main()
