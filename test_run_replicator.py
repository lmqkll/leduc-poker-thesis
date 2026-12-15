import unittest

import numpy as np

import run_replicator


class ReplicatorRunnerTests(unittest.TestCase):
    def test_formal_config_matches_the_author_freeze(self):
        config = run_replicator.replicator_config("formal", smoke=False)
        self.assertEqual(config["steps"], 10_000)
        self.assertEqual(config["epsilon"], 1e-6)
        self.assertEqual(config["random_initializations_per_seed"], 5)
        self.assertEqual(config["shift_sensitivity_multiplier"], 10.0)
        self.assertEqual(config["evidence_status"], "FORMAL")

    def test_smoke_is_visibly_non_evidence(self):
        config = run_replicator.replicator_config("smoke", smoke=True)
        self.assertIn("NOT THESIS EVIDENCE", config["evidence_status"])
        self.assertLess(config["steps"], run_replicator.FORMAL_STEPS)

    def test_robustness_seed_is_reproducible_and_seed_specific(self):
        self.assertEqual(
            run_replicator.robustness_seed(101),
            run_replicator.robustness_seed(101),
        )
        self.assertNotEqual(
            run_replicator.robustness_seed(101),
            run_replicator.robustness_seed(202),
        )

    def test_expected_labels_are_derived_from_conditions_and_budgets(self):
        labels = run_replicator.expected_labels()
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(labels[-2:], ["RandomBot", "CFR"])
        for condition in run_replicator.CONDITIONS:
            self.assertEqual(
                sum(label.startswith(f"{condition.name}_") for label in labels), 2
            )

    def test_tiny_seed_run_produces_all_required_analyses(self):
        labels = ["A", "B", "C"]
        matrix = np.asarray([
            [0.0, 0.2, -0.1],
            [-0.2, 0.0, 0.3],
            [0.1, -0.3, 0.0],
        ])
        config = run_replicator.replicator_config("tiny", smoke=True)
        result = run_replicator.run_seed(matrix, labels, 101, config)
        analyses = {row["analysis"] for row in result["rows"]}
        self.assertEqual(
            analyses,
            {"primary", "initialization_robustness", "shift_sensitivity_10x"},
        )
        self.assertEqual(len(result["random_results"]), 5)
        for item in [result["primary"], *result["random_results"], result["sensitivity"]]:
            self.assertTrue(np.allclose(item.trajectory.sum(axis=1), 1.0))


if __name__ == "__main__":
    unittest.main()
