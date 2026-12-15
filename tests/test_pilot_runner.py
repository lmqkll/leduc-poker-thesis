"""Preflight tests for strict pilot orchestration."""

import json
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout
import io
from unittest.mock import patch

import numpy as np

import leduc_ga_demo as demo
import pilot_runner as pilot


class PilotPlanningTests(unittest.TestCase):
    def test_formal_hof_pilot_refuses_a_changed_fitness_allocation(self):
        with self.assertRaises(ValueError) as caught:
            pilot.run_pilot(
                [30], shared_opponent_count=1, hands_per_opponent=1,
                run_id="invalid_hof_allocation",
            )
        self.assertIn("5 opponents x 200 hands", str(caught.exception))

    def test_budget_plan_uses_total_training_hands_exactly(self):
        plan = pilot.build_budget_plan(
            [600_000, 1_200_000], shared_opponent_count=5,
            hands_per_opponent=200,
        )
        self.assertEqual(pilot.hands_per_generation(5, 200), 30_000)
        self.assertEqual(plan[0], {
            "b_low": 600_000,
            "b_high": 2_400_000,
            "b_low_generations": 20,
            "b_high_generations": 80,
        })
        self.assertEqual(plan[1]["b_high"], 4_800_000)
        self.assertEqual(plan[1]["b_high_generations"], 160)

    def test_budget_plan_refuses_silent_rounding(self):
        with self.assertRaises(ValueError) as caught:
            pilot.build_budget_plan(
                [500_000], shared_opponent_count=5, hands_per_opponent=200
            )
        self.assertIn("never rounds", str(caught.exception))

    def test_pilot_seeds_are_stable_and_condition_specific(self):
        self.assertEqual(pilot.stable_seed("training:M0"),
                         pilot.stable_seed("training:M0"))
        self.assertNotEqual(pilot.stable_seed("training:M0"),
                            pilot.stable_seed("training:M2"))
        self.assertLess(pilot.stable_seed("training:M2"), 2 ** 63)

    def test_resume_difference_names_the_changed_field(self):
        message = pilot.describe_config_difference(
            {"core_source_sha256": "old", "n_workers": 2},
            {"core_source_sha256": "new", "n_workers": 2},
        )
        self.assertIn("core_source_sha256", message)
        self.assertIn("stored=old", message)
        self.assertIn("current=new", message)
        self.assertNotIn("n_workers", message)

    def test_runtime_estimate_accounts_for_all_three_hand_categories(self):
        with patch.object(pilot, "THROUGHPUT_HANDS_PER_SECOND", (10, 20)):
            fast, slow = pilot.estimate_runtime_seconds(
                training_hands=100,
                validation_hands=40,
                profiling_hands=60,
            )
        self.assertEqual(fast, 10.0)
        self.assertEqual(slow, 20.0)


class PilotProfilingTests(unittest.TestCase):
    def test_profile_reports_bins_and_candidate_level_coverage(self):
        condition = demo.CONDITION_BY_NAME["M1-long"]
        rng = np.random.default_rng(920)
        population = [
            demo.TabularBot(condition.memory_level, condition.window, rng=rng)
            for _ in range(4)
        ]
        profile = pilot.profile_population_memory(
            population, shared_opponent_count=2,
            hands_per_opponent=25, seed=921,
        )
        self.assertEqual(len(profile["bin_counts"]), 3)
        self.assertEqual(len(profile["bin_shares"]), 3)
        self.assertGreater(profile["total_decisions"], 0)
        self.assertAlmostEqual(sum(profile["bin_shares"]), 1.0)
        self.assertGreater(profile["mean_candidate_coverage"], 0.0)
        self.assertLessEqual(profile["max_candidate_coverage"], 1.0)
        self.assertEqual(len(profile["opponent_indices"]), 2)


class PilotSmokeTests(unittest.TestCase):
    def test_real_tiny_pilot_writes_auditable_outputs_and_resumes(self):
        # Formal population 30 is retained. One opponent x one hand makes one
        # generation exactly 30 training hands; B-high=120 therefore needs four
        # real generations while keeping this standing test small.
        with tempfile.TemporaryDirectory() as checkpoint_base, \
             tempfile.TemporaryDirectory() as summary_base:
            with redirect_stdout(io.StringIO()):
                completed = pilot.run_pilot(
                    [30], shared_opponent_count=1, hands_per_opponent=1,
                    run_id="smoke", n_workers=2, validation_hands=2,
                    checkpoint_base=checkpoint_base,
                    summary_base=summary_base, hof_enabled=False,
                )
            self.assertEqual(completed["status"], "complete")
            summary_dir = pathlib.Path(summary_base) / "smoke"
            for name in (
                    "pilot_manifest.json", "learning_curves.csv",
                    "memory_profiles.json", "pilot_summary.md"):
                self.assertTrue((summary_dir / name).is_file(), name)

            summary_text = (summary_dir / "pilot_summary.md").read_text(
                encoding="utf-8"
            )
            self.assertIn(
                "Training-Distribution Memory Profiles (T4 Only)", summary_text
            )
            self.assertIn("These are NOT the C6 mechanism measurement", summary_text)
            self.assertNotIn("Formal Population Memory Profiles", summary_text)
            self.assertIn("hall-of-fame enabled: False", summary_text)

            manifest = json.loads(
                (summary_dir / "pilot_manifest.json").read_text(encoding="utf-8")
            )
            config = manifest["config"]
            self.assertEqual(config["training_hands_per_generation"], 30)
            self.assertEqual(config["budget_plan"][0]["b_high"], 120)
            self.assertEqual(config["max_generations"], 4)
            self.assertTrue(config["validation_excluded_from_training_budget"])
            self.assertEqual(set(config["conditions"]), {"M0", "M1", "M2"})
            self.assertFalse(config["hall_of_fame"]["enabled"])

            profiles = json.loads(
                (summary_dir / "memory_profiles.json").read_text(encoding="utf-8")
            )
            # M0 is profiled too: its bin histogram is trivial with one bin, but
            # its coverage is the baseline against which M1/M2 coverage is read.
            self.assertEqual(
                {(row["condition"], row["training_hands"]) for row in profiles},
                {(name, budget)
                 for name in pilot.PILOT_CONDITIONS
                 for budget in (30, 120)},
            )
            # Both denominators must be present, and for M0 (one bin) they must
            # coincide: genome rows and infosets are the same set there.
            for row in profiles:
                profile = row["profile"]
                self.assertIn("mean_candidate_infoset_coverage", profile)
                self.assertEqual(profile["infoset_denominator"], demo.NUM_INFOSETS)
                if row["condition"] == "M0":
                    self.assertAlmostEqual(
                        profile["mean_candidate_coverage"],
                        profile["mean_candidate_infoset_coverage"],
                    )
                else:
                    self.assertLess(profile["mean_candidate_coverage"],
                                    profile["mean_candidate_infoset_coverage"])

            with redirect_stdout(io.StringIO()):
                resumed = pilot.run_pilot(
                    [30], shared_opponent_count=1, hands_per_opponent=1,
                    run_id="smoke", n_workers=2, validation_hands=2,
                    checkpoint_base=checkpoint_base,
                    summary_base=summary_base, resume=True, hof_enabled=False,
                )
            self.assertEqual(resumed["status"], "complete")

            with self.assertRaises(FileExistsError):
                pilot.run_pilot(
                    [30], shared_opponent_count=1, hands_per_opponent=1,
                    run_id="smoke", n_workers=2, validation_hands=2,
                    checkpoint_base=checkpoint_base,
                    summary_base=summary_base, hof_enabled=False,
                )


if __name__ == "__main__":
    unittest.main()
