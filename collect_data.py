"""Collect daily NOAA HMS detections and historical weather for the pilot area."""

import argparse
import csv
import json
import tempfile
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from wildfire import count_hotspots, features_for_day


def download(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as response:
                return response.read().decode("utf-8-sig")
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise ValueError(f"HTTP {error.code}") from None
        except (URLError, TimeoutError):
            if attempt == 2:
                raise ValueError("Source unavailable or request timed out") from None
        time.sleep(2 ** attempt)


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(content.encode("utf-8"))
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fire_points(payload, day, bbox):
    reader = csv.DictReader(StringIO(payload), skipinitialspace=True)
    reader.fieldnames = [field.strip() for field in reader.fieldnames or []]
    if not {"Lat", "Lon", "YearDay"} <= set(reader.fieldnames):
        raise ValueError("Invalid NOAA HMS fire-point header")
    west, south, east, north = bbox
    points = set()
    for row in reader:
        lat, lon = float(row["Lat"]), float(row["Lon"])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Invalid NOAA HMS coordinates")
        if row["YearDay"].strip() == day.strftime("%Y%j") and south <= lat <= north and west <= lon <= east:
            points.add((lat, lon))
    return points


def weather_temperature(payload, day):
    daily = json.loads(payload)["daily"]
    values = dict(zip(daily["time"], daily["temperature_2m_mean"], strict=True))
    value = values[day.isoformat()]
    if type(value) not in (int, float) or not -100 <= value <= 70:
        raise ValueError("Open-Meteo returned missing or invalid temperature")
    return value


def load_day(path, url, parse, stats):
    if path.exists():
        value = parse(path.read_text(encoding="utf-8"))
        stats["cached"] += 1
        return value
    payload = download(url)
    value = parse(payload)
    atomic_write(path, payload)
    stats["downloaded"] += 1
    return value


def collect(start, end, root, bbox, radius):
    area = ",".join(map(str, bbox))
    west, south, east, north = bbox
    cache = root / "raw" / area
    counts, weather, stats, errors = {}, {}, Counter(), []
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    for day in days:
        params = urlencode({
            "latitude": (south + north) / 2, "longitude": (west + east) / 2,
            "start_date": day, "end_date": day, "daily": "temperature_2m_mean", "timezone": "GMT",
        })
        try:
            weather[day] = load_day(
                cache / "open-meteo" / f"{day}.json",
                f"https://archive-api.open-meteo.com/v1/archive?{params}",
                lambda payload: weather_temperature(payload, day), stats,
            )
        except (ValueError, KeyError, TypeError) as error:
            errors.append({"day": str(day), "source": "open-meteo", "error": str(error)})
        try:
            points = load_day(
                root / "raw" / "noaa-hms" / f"hms_fire{day:%Y%m%d}.txt",
                "https://satepsanone.nesdis.noaa.gov/pub/FIRE/web/HMS/Fire_Points/Text/"
                f"{day:%Y/%m}/hms_fire{day:%Y%m%d}.txt",
                lambda payload: fire_points(payload, day, bbox), stats,
            )
            if points:
                counts[day] = count_hotspots(points, radius)
        except (ValueError, KeyError, TypeError) as error:
            errors.append({"day": str(day), "source": "noaa-hms", "error": str(error)})

    rows = []
    for day in [*days, end + timedelta(days=1)]:
        rows.append({
            **features_for_day(day, counts, allow_partial_week=True),
            "temp_lag_1": weather.get(day - timedelta(days=1)),
            "active_hotspots": counts.get(day),
        })
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(root / "features.csv", stream.getvalue())
    with (root / "downloads.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({
            "started_range": str(start), "ended_range": str(end), "utc": datetime.now(timezone.utc).isoformat(),
            "bbox": bbox, "source": "noaa-hms", "downloaded": stats["downloaded"], "cached": stats["cached"],
            "fire_days_with_detections": len(counts), "weather_days": len(weather), "errors": errors,
        }) + "\n")
    print(f"Downloaded: {stats['downloaded']}; cached: {stats['cached']}; errors: {len(errors)}")
    return bool(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("end", type=date.fromisoformat)
    parser.add_argument("--output", type=Path, default=Path("data/real"))
    parser.add_argument("--bbox", type=float, nargs=4, default=[-124.5, 38, -120, 42],
                        metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    args = parser.parse_args()
    if args.start > args.end or args.end >= datetime.now(timezone.utc).date():
        parser.error("Provide an ordered date range ending before today UTC")
    west, south, east, north = args.bbox
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        parser.error("Invalid bounding box")
    if args.start < date(2022, 7, 19):
        parser.error("The HMS text format used by this loader starts on 2022-07-19")
    raise SystemExit(collect(args.start, args.end, args.output, args.bbox, 1.0))


if __name__ == "__main__":
    main()
