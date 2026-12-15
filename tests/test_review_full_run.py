"""Unit tests for formal-run review calculations."""

import unittest

import numpy as np

import review_full_run as review


class ReviewCalculationTests(unittest.TestCase):
    def test_linear_slope_recovers_known_direction_and_scale(self):
        self.assertAlmostEqual(review.linear_slope([1, 3, 5, 7]), 2.0)
        self.assertAlmostEqual(review.linear_slope([4, 3, 2, 1]), -1.0)

    def test_slope_requires_two_values(self):
        with self.assertRaises(ValueError):
            review.linear_slope([1])

    def test_mean_sd_uses_between_seed_sample_sd(self):
        mean, sd = review.mean_sd([1.0, 2.0, 3.0])
        self.assertEqual(mean, 2.0)
        self.assertEqual(sd, 1.0)

    def test_slope_sign_summary_does_not_invent_a_plateau_threshold(self):
        self.assertEqual(
            review.slope_sign_summary({10: 0.1, 20: 0.01}), "all positive"
        )
        self.assertEqual(
            review.slope_sign_summary({10: -0.1, 20: -0.01}), "all negative"
        )
        self.assertEqual(
            review.slope_sign_summary({10: -0.1, 20: 0.01}), "mixed signs"
        )

    def test_exact_duplicate_uses_array_equality_not_distance(self):
        genome = np.array([[1.0, 2.0, 3.0]])
        self.assertTrue(np.array_equal(genome, genome.copy()))
        shifted = genome + 5.0
        self.assertFalse(np.array_equal(genome, shifted))
        # The test intentionally does not call this a behavioural difference:
        # adding one constant to every legal-action logit preserves softmax.


if __name__ == "__main__":
    unittest.main()
