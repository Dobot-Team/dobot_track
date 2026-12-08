"""CPU-only tests for native replay reporting and input ordering."""

from pathlib import Path
import tempfile
import unittest

from deploy.dobottrack.streaming_pytorch import compare, frame_paths, summarize


class StreamingReplayTest(unittest.TestCase):
    def test_frame_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["000003.PNG", "notes.txt", "000001.jpg", "000002.jpeg"]:
                (root / name).touch()
            self.assertEqual(
                [p.name for p in frame_paths(root, 2)],
                ["000001.jpg", "000002.jpeg"],
            )

    def test_empty_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                frame_paths(Path(directory))

    def test_latency_windows(self):
        rows = [{"latency_ms": value} for value in [100, 10, 20, 30]]
        result = summarize(rows, warmup=1, history_start=2)
        self.assertEqual(result["steady"]["median_ms"], 20)
        self.assertEqual(result["full_history"]["median_ms"], 25)
        self.assertIsNone(summarize(rows, 1, 5)["full_history"])

    def test_comparison(self):
        baseline = [{"frame": "a.jpg", "trajectory": [[0, 0, 0]] * 8}]
        cached = [{"frame": "a.jpg", "trajectory": [[0.1, 0, -0.2]] * 8}]
        result = compare(baseline, cached)
        self.assertEqual(result["trajectory_max_abs_error"], [0.1, 0.0, 0.2])
        with self.assertRaises(ValueError):
            compare(baseline, [{"frame": "b.jpg", "trajectory": [[0, 0, 0]] * 8}])


if __name__ == "__main__":
    unittest.main()
