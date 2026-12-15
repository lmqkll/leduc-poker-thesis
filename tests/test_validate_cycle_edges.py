import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import validate_cycle_edges as target


class CycleEdgeValidationTests(unittest.TestCase):
    def test_finds_one_unique_cycle_without_rotational_duplicates(self):
        labels = ["A", "B", "C", "D"]
        matrix = np.zeros((4, 4), dtype=float)
        for winner, loser, payoff in ((0, 1, 0.2), (1, 2, 0.3), (2, 0, 0.4)):
            matrix[winner, loser] = payoff
            matrix[loser, winner] = -payoff
        cycles = target.find_unique_three_cycles(labels, matrix)
        self.assertEqual(len(cycles), 1)
        self.assertEqual(cycles[0]["orientation"], ["A", "B", "C"])
        self.assertEqual(
            [(row["winner"], row["loser"]) for row in cycles[0]["edges"]],
            [("A", "B"), ("B", "C"), ("C", "A")],
        )

    def test_acyclic_matrix_has_no_cycle(self):
        labels = ["A", "B", "C"]
        matrix = np.array([[0, 1, 1], [-1, 0, 1], [-1, -1, 0]], dtype=float)
        self.assertEqual(target.find_unique_three_cycles(labels, matrix), [])

    def test_diagnostic_seed_is_stable_and_edge_specific(self):
        first = target.diagnostic_seed(101, "A", "B", 0)
        self.assertEqual(first, target.diagnostic_seed(101, "A", "B", 0))
        self.assertNotEqual(first, target.diagnostic_seed(101, "B", "A", 0))
        self.assertNotEqual(first, target.diagnostic_seed(101, "A", "B", 1))

    def test_tagged_output_is_separate_and_rejects_path_traversal(self):
        tagged = target.diagnostic_output_root("formal", "r20_start100")
        self.assertEqual(
            tagged,
            Path("measurements") / "analysis" / "formal" / "r20_start100",
        )
        with self.assertRaises(ValueError):
            target.diagnostic_output_root("formal", "../outside")

    def test_writer_refuses_to_overwrite_existing_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target.write_outputs(root, [], [], ["report"], {"status": "test"})
            manifest = json.loads(
                (root / "cycle_edge_replication_manifest.json").read_text("utf-8")
            )
            self.assertEqual(manifest["status"], "test")
            with self.assertRaises(FileExistsError):
                target.write_outputs(root, [], [], ["report"], {"status": "test"})


if __name__ == "__main__":
    unittest.main()
