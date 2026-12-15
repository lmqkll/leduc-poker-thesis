import unittest

import measure_validation_schedule_sensitivity as target


class ValidationScheduleSensitivityTests(unittest.TestCase):
    def test_schedule_seeds_are_stable_unique_and_start_with_formal(self):
        first = target.validation_schedule_seeds(10)
        self.assertEqual(first, target.validation_schedule_seeds(10))
        self.assertEqual(first[0], target.VALIDATION_SEED)
        self.assertEqual(len(set(first)), 10)

    def test_summary_uses_condition_level_means_for_schedule_sd(self):
        rows = []
        # Condition X has schedule-level means 2 and 5, so sample SD=sqrt(4.5).
        values = {0: (1.0, 3.0), 1: (4.0, 6.0)}
        for schedule_index, differences in values.items():
            for replication_seed, difference in zip((101, 202), differences):
                rows.append({
                    "condition": "X",
                    "replication_seed": replication_seed,
                    "schedule_index": schedule_index,
                    "schedule_seed": 90_000 + schedule_index,
                    "is_formal_schedule": schedule_index == 0,
                    "paired_difference": difference,
                })
        original = target.CONDITIONS
        try:
            target.CONDITIONS = (type("Condition", (), {"name": "X"})(),)
            schedule_rows, seed_rows, condition_rows = target.summarize_rows(rows)
        finally:
            target.CONDITIONS = original
        self.assertEqual(len(schedule_rows), 2)
        self.assertEqual(len(seed_rows), 2)
        self.assertAlmostEqual(
            condition_rows[0]["sample_sd_of_condition_effect_across_schedules"],
            (4.5 ** 0.5),
        )
        self.assertEqual(
            condition_rows[0]["formal_condition_mean_paired_difference"], 2.0
        )

    def test_requires_multiple_schedules(self):
        with self.assertRaises(ValueError):
            target.validation_schedule_seeds(1)

    def test_output_root_rejects_path_traversal(self):
        with self.assertRaises(ValueError):
            target.output_root("formal", "..")
        with self.assertRaises(ValueError):
            target.output_root("../formal", "diagnostic")


if __name__ == "__main__":
    unittest.main()
