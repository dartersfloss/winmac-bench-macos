import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCORER = Path(__file__).resolve().parents[1] / "score-bench-log.py"


class MetalCacheScoreTests(unittest.TestCase):
    def test_reports_cache_metadata_for_both_log_formats(self):
        cache_path = "/example/Metal Cache"
        formats = (
            ("metal4", "12 shards read, req_tpg=1", 12),
            ("metal3", "16 pipeline archives read", 16),
        )

        for compiler, archive_log, expected_count in formats:
            with self.subTest(compiler=compiler), tempfile.TemporaryDirectory() as directory:
                run_dir = Path(directory)
                (run_dir / "winmac.log").write_text(
                    f"winmac_metal: shader cache {cache_path} "
                    f"(compiler={compiler}, {archive_log})\n",
                    encoding="utf-8",
                )
                result = subprocess.run(
                    [sys.executable, str(SCORER), str(run_dir), "--json"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                cache = json.loads(result.stdout)["cache"]

                self.assertEqual(cache["metal_cache_path"], cache_path)
                self.assertEqual(cache["compiler"], compiler)
                self.assertEqual(cache["shards_read"], expected_count)
