import tempfile
import unittest

import numpy as np

import leduc_core
import leduc_tournament


class TournamentTests(unittest.TestCase):
    class PassiveBot:
        memory_level = 0
        memory_window = 10

        def act(self, state, mem_bin, rng):
            del mem_bin, rng
            legal = state.legal_actions()
            return 0 if 0 in legal else 1

    class AggressiveBot:
        memory_level = 0
        memory_window = 10

        def act(self, state, mem_bin, rng):
            del mem_bin, rng
            legal = state.legal_actions()
            return 2 if 2 in legal else 1

    def _entrant(self, label, condition, budget, seed=101, genome=None):
        rng = np.random.default_rng(zlib_seed(label))
        bot = leduc_core.TabularBot(
            condition.memory_level,
            condition.window,
            genome=genome,
            rng=rng,
        )
        return leduc_tournament.TournamentEntrant(
            label=label,
            kind="evolved",
            bot=bot,
            key=label,
            condition=condition.name,
            budget=budget,
            seed=seed,
        )

    def test_pairing_count_is_derived_from_entrant_count(self):
        for n in (1, 2, 8, 10):
            self.assertEqual(
                leduc_tournament.pairing_count(n),
                len(list(__import__("itertools").combinations_with_replacement(range(n), 2))),
            )

    def test_pairing_seed_is_stable_and_order_independent(self):
        first = leduc_tournament.pairing_seed(101, "M0_B-low", "CFR")
        second = leduc_tournament.pairing_seed(101, "CFR", "M0_B-low")
        self.assertEqual(first, second)
        self.assertNotEqual(first, leduc_tournament.pairing_seed(202, "CFR", "M0_B-low"))

    def test_payoff_direction_canary_has_the_expected_sign(self):
        """A check/fold bot loses exactly one chip per hand to an always-raiser."""
        passive_score = leduc_tournament.play_match(
            self.PassiveBot(), self.AggressiveBot(), 200, np.random.default_rng(123)
        )
        aggressive_score = leduc_tournament.play_match(
            self.AggressiveBot(), self.PassiveBot(), 200, np.random.default_rng(456)
        )
        self.assertEqual(passive_score, -1.0)
        self.assertEqual(aggressive_score, 1.0)

    def test_legal_softmax_ignores_impossible_action_logits(self):
        genome_a = np.zeros((leduc_core.NUM_INFOSETS * 3, 3))
        genome_b = genome_a.copy()
        genome_b[0, 0] = 1_000.0
        legal = (1, 2)
        probabilities_a = leduc_tournament.legal_softmax(genome_a, 3, 0, 0, legal)
        probabilities_b = leduc_tournament.legal_softmax(genome_b, 3, 0, 0, legal)
        self.assertTrue(np.array_equal(probabilities_a, probabilities_b))
        self.assertEqual(leduc_tournament.total_variation(probabilities_a, probabilities_b), 0)

    def test_small_tournament_measures_diagonal_and_is_zero_sum_off_diagonal(self):
        # Include both budgets for every current condition so the C7 gate is exercised.
        entrants = []
        for condition in leduc_core.CONDITIONS:
            entrants.append(self._entrant(f"{condition.name}_B-low", condition, "B-low"))
            entrants.append(self._entrant(f"{condition.name}_B-high", condition, "B-high"))
        entrants.extend([
            leduc_tournament.TournamentEntrant(
                "RandomBot", "random", leduc_core.RandomBot()
            ),
            leduc_tournament.TournamentEntrant(
                "CFR", "cfr", leduc_core.RandomBot()
            ),
        ])
        result = leduc_tournament.run_seed_tournament(
            entrants, experiment_seed=101, hands_per_pairing=4
        )
        matrix = result["payoff_matrix"]
        off_diagonal = matrix + matrix.T
        np.fill_diagonal(off_diagonal, 0)
        self.assertTrue(np.array_equal(off_diagonal, np.zeros_like(matrix)))
        self.assertEqual(
            len(result["pairings"]),
            leduc_tournament.pairing_count(len(entrants)),
        )
        self.assertEqual(len(np.diag(matrix)), len(entrants))
        self.assertEqual(len(result["profiles"]), len(leduc_core.CONDITIONS) * 2)
        self.assertEqual(len(result["duplicate_checks"]), len(leduc_core.CONDITIONS))

    def test_c7_no_shared_recurrent_cell_is_not_measurable(self):
        condition = leduc_core.CONDITION_BY_NAME["M1"]
        low = self._entrant("M1_B-low", condition, "B-low")
        high = self._entrant("M1_B-high", condition, "B-high")
        low_profile = leduc_tournament.ProfileAccumulator(low.bot.n_bins)
        high_profile = leduc_tournament.ProfileAccumulator(high.bot.n_bins)
        result = leduc_tournament._duplicate_metrics(
            low, high, low_profile, high_profile
        )
        self.assertEqual(result["functional_duplicate_status"], "not_measurable")
        self.assertIsNone(result["maximum_tv"])

    def test_saved_tournament_round_trips_matrix_and_labels(self):
        labels = ["A", "B"]
        result = {
            "seed": 101,
            "hands_per_pairing": 5_000,
            "labels": labels,
            "payoff_matrix": np.asarray([[0.1, 0.2], [-0.2, -0.1]]),
            "pairings": [
                {"index_a": 0, "index_b": 0, "entrant_a": "A", "entrant_b": "A",
                 "hands": 5_000, "match_seed": 1, "payoff_a": 0.1},
                {"index_a": 0, "index_b": 1, "entrant_a": "A", "entrant_b": "B",
                 "hands": 5_000, "match_seed": 2, "payoff_a": 0.2},
                {"index_a": 1, "index_b": 1, "entrant_a": "B", "entrant_b": "B",
                 "hands": 5_000, "match_seed": 3, "payoff_a": -0.1},
            ],
            "profiles": [],
            "duplicate_checks": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            manifest = leduc_tournament.save_seed_tournament(result, directory)
            with np.load(f"{directory}/payoff_matrix.npz", allow_pickle=False) as archive:
                restored = archive["payoff_matrix"]
                restored_labels = archive["labels"].astype(str).tolist()
        self.assertTrue(np.array_equal(restored, result["payoff_matrix"]))
        self.assertEqual(restored_labels, labels)
        self.assertTrue(manifest["diagonal_measured"])


def zlib_seed(text):
    import zlib
    return zlib.crc32(text.encode("utf-8"))


if __name__ == "__main__":
    unittest.main()
