import tempfile
import unittest

import numpy as np

import leduc_cfr


class _FakePolicy:
    pass


class _AverageOnlySolver:
    def __init__(self, game):
        self.game = game
        self.iterations = 0
        self.average_calls = 0

    def evaluate_and_update_policy(self):
        self.iterations += 1

    def average_policy(self):
        self.average_calls += 1
        return _FakePolicy()

    def current_policy(self):
        raise AssertionError("The CFR current policy must never be requested")


class CFRBenchmarkTests(unittest.TestCase):
    def test_environment_records_a_real_open_spiel_version(self):
        version = leduc_cfr._environment()["open_spiel"]
        self.assertNotEqual(version, "unknown")
        self.assertRegex(version, r"^\d+\.\d+")

    def test_training_uses_average_policy_and_logs_exploitability(self):
        seen = []

        def fake_exploitability(game, policy):
            self.assertIsInstance(policy, _FakePolicy)
            seen.append(policy)
            return 0.25

        benchmark = leduc_cfr.train_cfr_benchmark(
            iterations=3,
            log_every=2,
            solver_factory=_AverageOnlySolver,
            exploitability_fn=fake_exploitability,
        )
        self.assertIsInstance(benchmark.policy, _FakePolicy)
        self.assertEqual([row["iteration"] for row in benchmark.exploitability_log], [2, 3])
        self.assertEqual(benchmark.final_exploitability, 0.25)
        self.assertGreaterEqual(len(seen), 3)

    def test_saved_average_policy_round_trips_exactly(self):
        benchmark = leduc_cfr.train_cfr_benchmark(iterations=2, log_every=1)
        original = benchmark.policy.action_probability_array.copy()
        with tempfile.TemporaryDirectory() as directory:
            manifest = leduc_cfr.save_cfr_benchmark(benchmark, directory)
            loaded = leduc_cfr.load_cfr_benchmark(directory, expected_iterations=2)
        self.assertTrue(manifest["uses_average_policy"])
        self.assertTrue(np.array_equal(original, loaded.policy.action_probability_array))
        self.assertEqual(loaded.iterations, 2)
        self.assertEqual(loaded.final_exploitability, benchmark.final_exploitability)

    def test_loader_rejects_wrong_iteration_count(self):
        benchmark = leduc_cfr.train_cfr_benchmark(iterations=1, log_every=1)
        with tempfile.TemporaryDirectory() as directory:
            leduc_cfr.save_cfr_benchmark(benchmark, directory)
            with self.assertRaisesRegex(ValueError, "expected 2"):
                leduc_cfr.load_cfr_benchmark(directory, expected_iterations=2)


if __name__ == "__main__":
    unittest.main()
