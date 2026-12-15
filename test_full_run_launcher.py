"""Standing tests for the frozen full-grid launcher."""

import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import full_run_launcher as launcher
import leduc_ga_demo as demo


class FullRunPlanningTests(unittest.TestCase):
    def test_canonical_seeds_and_condition_driven_cells(self):
        self.assertEqual(launcher.EXPERIMENT_SEEDS, (101, 202, 303))
        self.assertEqual(len(set(launcher.EXPERIMENT_SEEDS)), 3)
        cells = launcher.planned_run_cells()
        expected = [
            (condition.name, seed)
            for condition in demo.CONDITIONS
            for seed in launcher.EXPERIMENT_SEEDS
        ]
        self.assertEqual(cells, expected)

    def test_formal_budget_plan_is_exact(self):
        plan = launcher.formal_plan()
        self.assertEqual(plan["hands_per_generation"], 30_000)
        self.assertEqual(plan["max_generations"], 272)
        self.assertEqual(plan["budget_levels"], [
            {
                "name": "B-low", "hands": 2_040_000, "generations": 68,
                "checkpoint_generation": 67,
            },
            {
                "name": "B-high", "hands": 8_160_000, "generations": 272,
                "checkpoint_generation": 271,
            },
        ])
        total = (
            len(launcher.planned_run_cells()) * plan["max_generations"]
            * plan["hands_per_generation"]
        )
        self.assertEqual(total, 97_920_000)

    def test_formal_config_has_no_unfrozen_fitness_knobs(self):
        with tempfile.TemporaryDirectory() as checkpoint_root, \
             tempfile.TemporaryDirectory() as summary_root:
            config = launcher._run_config(
                pathlib.Path(checkpoint_root), pathlib.Path(summary_root),
                n_workers=2, smoke=False,
            )
        self.assertEqual(config["evidence_status"], "FORMAL THESIS RUN")
        self.assertEqual(config["experiment_seeds"], [101, 202, 303])
        self.assertEqual(config["shared_opponents"], 5)
        self.assertEqual(config["hands_per_opponent"], 200)
        self.assertTrue(config["hall_of_fame"]["enabled"])
        self.assertEqual(config["hall_of_fame"]["capacity"], 5)

    def test_smoke_config_is_visibly_non_evidence(self):
        with tempfile.TemporaryDirectory() as checkpoint_root, \
             tempfile.TemporaryDirectory() as summary_root:
            config = launcher._run_config(
                pathlib.Path(checkpoint_root), pathlib.Path(summary_root),
                n_workers=1, smoke=True,
            )
        self.assertIn("SMOKE ONLY", config["evidence_status"])
        self.assertFalse(config["hall_of_fame"]["enabled"])
        self.assertEqual(config["max_generations"], 2)
        self.assertEqual(config["training_hands_per_generation"], 30)

    def test_resume_difference_names_changed_seed_list(self):
        message = launcher.describe_config_difference(
            {"experiment_seeds": [101, 202, 303], "n_workers": 2},
            {"experiment_seeds": [101, 202, 404], "n_workers": 2},
        )
        self.assertIn("experiment_seeds", message)
        self.assertNotIn("n_workers", message)


class EntrantExtractionTests(unittest.TestCase):
    def test_extracts_exact_checkpoint_champions_and_round_trips(self):
        conditions = demo.CONDITIONS[:2]
        seeds = (101,)
        levels = (
            {"name": "B-low", "hands": 30, "generations": 1,
             "checkpoint_generation": 0},
            {"name": "B-high", "hands": 60, "generations": 2,
             "checkpoint_generation": 1},
        )

        with tempfile.TemporaryDirectory() as checkpoint_dir, \
             tempfile.TemporaryDirectory() as summary_dir:
            checkpoint_root = pathlib.Path(checkpoint_dir)
            summary_root = pathlib.Path(summary_dir)
            expected = {}
            checkpoints = {}
            for condition in conditions:
                rows = demo.NUM_INFOSETS * demo.MEMORY_BINS[
                    condition.memory_level
                ]
                for level in levels:
                    path = demo.checkpoint_path(
                        checkpoint_root, condition, 101,
                        level["checkpoint_generation"],
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                    population = np.zeros((2, rows, demo.NUM_ACTIONS), dtype=float)
                    population[1].fill(level["checkpoint_generation"] + 1.5)
                    key = f"{condition.name}__{level['name']}__seed_101"
                    expected[key] = population[1].copy()
                    checkpoints[str(path)] = {
                        "condition_name": condition.name,
                        "run_seed": 101,
                        "generation": level["checkpoint_generation"],
                        "fitness": np.array([-1.0, 2.0]),
                        "evaluated_population_genomes": population,
                    }

            def fake_load(path):
                return checkpoints[str(path)]

            with patch.object(demo, "load_generation_checkpoint",
                              side_effect=fake_load):
                result = launcher.extract_entrants(
                    checkpoint_root, summary_root,
                    conditions=conditions, seeds=seeds,
                    budget_levels=levels,
                )

            self.assertEqual(result["entrant_count"], len(expected))
            with np.load(summary_root / "entrants.npz", allow_pickle=False) as data:
                self.assertEqual(set(data.files), set(expected))
                for key, genome in expected.items():
                    self.assertTrue(np.array_equal(data[key], genome), key)

            manifest = json.loads(
                (summary_root / "entrants_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(manifest["entrant_count"], len(expected))
            self.assertTrue(all(row["best_population_index"] == 1
                                for row in manifest["entrants"]))
            self.assertTrue(all(row["genome_sha256"]
                                == launcher.genome_sha256(expected[row["key"]])
                                for row in manifest["entrants"]))


if __name__ == "__main__":
    unittest.main()
