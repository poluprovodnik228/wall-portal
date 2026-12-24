import tempfile
import unittest
from pathlib import Path

from analyze_tracking import FRAME_HEADER, TRACE_HEADER, summarize


class AnalyzeTrackingTest(unittest.TestCase):
    def test_counts_and_censored_reacquisition(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            with (d / "frames.tsv").open("w") as f:
                f.write("\t".join(FRAME_HEADER) + "\n")
                f.write("100\ta.jpg\t1\t1\t0\t0\t0\t0\t0\tp\t0\t0\t1\t1\n")
                f.write("200\tb.jpg\t1\t1\t0\t0\t0\t0\t0\tp\t0\t0\t1\t1\n")
            with (d / "observations.tsv").open("w") as f:
                f.write("\t".join(TRACE_HEADER) + "\n")
                for t, fresh, held in [(100, "false", "false"), (200, "true", "false"), (300, "false", "true"), (400, "true", "false"), (500, "false", "false")]:
                    row = {key: "" for key in TRACE_HEADER}
                    row.update(capture_us=str(t), fresh_face=fresh, held_face=held, inference_ms="5", accepted_xyz="1,2,3" if fresh == "true" else "", calibrated="true", jump_rejected="false")
                    f.write("\t".join(row[k] for k in TRACE_HEADER) + "\n")
            result = summarize(d, "observations.tsv")
            self.assertEqual(result["tracking"]["reacquisitions"], {"count": 1, "duration_us": [100], "median_ms": 0.1, "p95_ms": 0.1, "trailing_loss_censored": True})
            self.assertEqual(result["tracking"]["fresh_face_not_held"], 2)
            self.assertEqual(result["tracking"]["calibrated_accepted_geometry"], 2)
            self.assertEqual(result["frames"]["missing_processed_timestamps"], 0)


if __name__ == "__main__":
    unittest.main()
