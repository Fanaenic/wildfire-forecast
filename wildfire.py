"""Build a daily feature table from regional satellite observations."""

import argparse
import csv
import math
from collections import defaultdict
from datetime import date, timedelta


def count_hotspots(points, radius_km):
    """Count connected groups separated by more than the configured radius."""
    remaining = set(points)
    groups = 0
    while remaining:
        frontier = [remaining.pop()]
        groups += 1
        while frontier:
            lat, lon = frontier.pop()
            neighbors = set()
            for other_lat, other_lon in remaining:
                delta_lat = math.radians(other_lat - lat)
                delta_lon = math.radians(other_lon - lon)
                haversine = math.sin(delta_lat / 2) ** 2 + (
                    math.cos(math.radians(lat))
                    * math.cos(math.radians(other_lat))
                    * math.sin(delta_lon / 2) ** 2
                )
                distance = 12742 * math.asin(math.sqrt(min(1.0, haversine)))
                if distance <= radius_km:
                    neighbors.add((other_lat, other_lon))
            remaining.difference_update(neighbors)
            frontier.extend(neighbors)
    return groups


def features_for_day(day, counts, *, allow_partial_week=False):
    previous_week = [counts.get(day - timedelta(days=lag)) for lag in range(1, 8)]
    available = [value for value in previous_week if value is not None]
    row = {
        "date": day.isoformat(),
        "month": day.month,
        "day_of_year": day.timetuple().tm_yday,
        "lag_1": previous_week[0],
        "lag_7": previous_week[-1],
        "mean_previous_7": (
            sum(available) / len(available)
            if available and (allow_partial_week or len(available) == 7) else None
        ),
    }
    if allow_partial_week:
        row["observed_previous_7"] = len(available)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detections", help="CSV with date, latitude, longitude")
    parser.add_argument("coverage", help="CSV with date for each verified complete day")
    parser.add_argument("output")
    parser.add_argument("--radius-km", type=float, default=1.0)
    args = parser.parse_args()
    if not math.isfinite(args.radius_km) or args.radius_km <= 0:
        parser.error("--radius-km must be finite and positive")

    points_by_day = defaultdict(list)
    with open(args.detections, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            latitude, longitude = float(row["latitude"]), float(row["longitude"])
            if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                parser.error("Detection coordinates are outside their valid range")
            points_by_day[date.fromisoformat(row["date"])].append((latitude, longitude))
    with open(args.coverage, encoding="utf-8-sig", newline="") as stream:
        complete_days = {date.fromisoformat(row["date"]) for row in csv.DictReader(stream)}
    if not complete_days:
        parser.error("Coverage must contain at least one complete day")

    counts = {
        day: count_hotspots(points_by_day[day], args.radius_km)
        for day in complete_days
    }
    first_day = min(complete_days)
    last_day = max(complete_days)
    rows = []
    for offset in range((last_day - first_day).days + 2):
        day = first_day + timedelta(days=offset)
        rows.append({**features_for_day(day, counts), "active_hotspots": counts.get(day)})
    with open(args.output, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
