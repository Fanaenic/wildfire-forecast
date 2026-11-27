import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from collect_data import collect
from wildfire import features_for_day


class PipelineTests(unittest.TestCase):
    def test_partial_week_excludes_target_day(self):
        day = date(2024, 8, 8)
        counts = {day: 100, day - timedelta(days=1): 2, day - timedelta(days=2): 0}
        row = features_for_day(day, counts, allow_partial_week=True)
        self.assertEqual(row["lag_1"], 2)
        self.assertIsNone(row["lag_7"])
        self.assertEqual(row["mean_previous_7"], 1)
        self.assertEqual(row["observed_previous_7"], 2)

    def test_empty_region_stays_missing_and_second_run_reads_cache(self):
        day = date(2024, 8, 1)
        weather = json.dumps({"daily": {"time": [str(day)], "temperature_2m_mean": [23]}})
        fires = f"Lon,Lat,YearDay\n-110,39,{day:%Y%j}\n"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("collect_data.download", side_effect=[weather, fires]) as download:
                args = day, day, root, [-124.5, 38, -120, 42], 1
                self.assertFalse(collect(*args))
                self.assertFalse(collect(*args))
                self.assertEqual(download.call_count, 2)
            with (root / "features.csv").open(newline="") as stream:
                first, next_day = list(csv.DictReader(stream))
            self.assertEqual(first["active_hotspots"], "")
            self.assertEqual(next_day["lag_1"], "")
            self.assertEqual(next_day["temp_lag_1"], "23")


if __name__ == "__main__":
    unittest.main()
