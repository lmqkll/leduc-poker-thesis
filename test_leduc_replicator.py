import unittest

import numpy as np

import leduc_replicator


class ReplicatorTests(unittest.TestCase):
    def test_positive_shift_uses_frozen_minimum_rule(self):
        matrix = np.asarray([[0.1, -2.0], [3.0, -0.5]])
        shifted, shift = leduc_replicator.positive_payoff_shift(matrix, 1e-6)
        self.assertEqual(shift, 2.000001)
        self.assertTrue(np.all(shifted > 0))
        self.assertAlmostEqual(float(shifted.min()), 1e-6, places=12)

    def test_larger_shift_is_explicitly_separate_from_primary_rule(self):
        matrix = np.asarray([[0.0, -2.0], [1.0, 0.0]])
        primary, primary_constant = leduc_replicator.positive_payoff_shift(
            matrix, 1e-6
        )
        sensitivity, sensitivity_constant = leduc_replicator.positive_payoff_shift(
            matrix, 1e-6, shift_multiplier=10.0
        )
        self.assertEqual(sensitivity_constant, primary_constant * 10)
        self.assertTrue(np.all(primary > 0))
        self.assertTrue(np.all(sensitivity > 0))

    def test_shares_remain_nonnegative_and_sum_to_one_at_every_step(self):
        matrix = np.asarray([[0.0, 1.0], [-1.0, 0.0]])
        result = leduc_replicator.run_replicator(
            matrix, [0.5, 0.5], steps=100, epsilon=1e-6
        )
        self.assertTrue(np.all(result.trajectory >= 0))
        self.assertTrue(np.allclose(result.trajectory.sum(axis=1), 1.0))

    def test_neutral_game_keeps_the_initial_population_fixed(self):
        matrix = np.zeros((3, 3))
        initial = np.asarray([0.2, 0.3, 0.5])
        result = leduc_replicator.run_replicator(
            matrix, initial, steps=20, epsilon=1e-6
        )
        expected = np.repeat(initial[None, :], 21, axis=0)
        self.assertTrue(np.allclose(result.trajectory, expected))
        self.assertTrue(np.allclose(result.time_averaged_share, initial))

    def test_dominant_strategy_increases_and_extinction_is_first_passage(self):
        matrix = np.asarray([[1.0, 1.0], [0.0, 0.0]])
        result = leduc_replicator.run_replicator(
            matrix, [0.5, 0.5], steps=50, epsilon=0.1
        )
        self.assertGreater(result.final_share[0], result.trajectory[0, 0])
        below = np.flatnonzero(result.trajectory[:, 1] < leduc_replicator.EXTINCTION_THRESHOLD)
        self.assertEqual(result.time_to_extinction[1], int(below[0]))

    def test_random_initializations_are_reproducible_and_interior(self):
        first = leduc_replicator.random_initial_shares(10, 5, seed=101)
        second = leduc_replicator.random_initial_shares(10, 5, seed=101)
        self.assertTrue(np.array_equal(first, second))
        self.assertTrue(np.all(first > 0))
        self.assertTrue(np.allclose(first.sum(axis=1), 1.0))

    def test_horizon_and_epsilon_have_no_silent_defaults(self):
        with self.assertRaises(TypeError):
            leduc_replicator.run_replicator(np.zeros((2, 2)), [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
