import json
import tempfile
import unittest
from pathlib import Path

import measure_randombot_best_response as target


class RandomBotBestResponseMeasurementTests(unittest.TestCase):
    def test_exact_values_match_known_leduc_result(self):
        result = target.compute_best_response_values()
        self.assertAlmostEqual(result["player_values"][0], 2.0875, places=12)
        self.assertAlmostEqual(
            result["player_values"][1], 2.659722222222222, places=12
        )
        self.assertAlmostEqual(
            result["seat_averaged_value"], 2.373611111111111, places=12
        )
        self.assertAlmostEqual(
            result["uniform_random_exploitability"],
            2.373611111111111,
            places=12,
        )

    def test_writer_refuses_to_overwrite(self):
        result = {
            "player_values": [1.0, 2.0],
            "seat_averaged_value": 1.5,
            "uniform_random_exploitability": 1.5,
        }
        manifest = {"status": "test"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target.write_outputs(root, result, manifest)
            stored = json.loads(
                (root / "randombot_best_response_manifest.json").read_text("utf-8")
            )
            self.assertEqual(stored["status"], "test")
            with self.assertRaises(FileExistsError):
                target.write_outputs(root, result, manifest)

    def test_output_root_rejects_path_traversal(self):
        with self.assertRaises(ValueError):
            target.output_root("formal", "..")
        with self.assertRaises(ValueError):
            target.output_root("../formal", "diagnostic")


if __name__ == "__main__":
    unittest.main()
