"""Exercise shutdown behavior with synthetic sensor readings and an idle subprocess."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import guard


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        zone = self.root / "thermal_zone0"
        zone.mkdir()
        (zone / "type").write_text("cpu-test")
        self.temp = zone / "temp"
        self.temp.write_text("41000")
        clock = self.root / "clock"
        clock.write_text("1000000")
        for key, value in [("THERMAL", self.root), ("CLOCK", clock)]:
            swap = patch.object(guard, key, value)
            swap.start()
            self.addCleanup(swap.stop)

    def test_stops_an_active_child_at_cutoff(self):
        script = ("import sys,time; from pathlib import Path; "
                  "Path(sys.argv[1]).write_text('90000'); time.sleep(2); "
                  "Path(sys.argv[2]).touch()")
        log = self.root / "test.csv"
        finished = self.root / "finished"
        self.assertEqual(guard.run(log, [sys.executable, "-c", script,
                                        str(self.temp), str(finished)]), 75)
        self.assertFalse(finished.exists())
        with log.open() as f:
            self.assertEqual(float(list(csv.DictReader(f))[-1]["peak_cpu_c"]), 90.0)

    def test_starts_only_with_valid_sensors_and_required_power(self):
        marker = self.root / "started"
        command = ["touch", str(marker)]
        with patch.object(guard, "ac_online", return_value=False):
            self.assertEqual(guard.run(self.root / "ac.csv", command, require_ac=True), 75)
        self.temp.unlink()
        with self.assertRaises(OSError):
            guard.run(self.root / "missing.csv", command)
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
