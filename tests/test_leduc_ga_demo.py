"""Standing tests for the spec-compatible Leduc baseline.

After the 2026-08-08 module split, `demo` is a re-export shim. A patch must
target the module whose code LOOKS THE NAME UP -- that is, the caller's
module -- not the shim and not necessarily the module that defines it.
`from x import y` copies an entry into a second namespace, so replacing the
copy leaves the original caller resolving its own. Example: `source_sha256`
is defined in `leduc_checkpoints` but called from `leduc_evolution`, so it
is patched on `evolution`. `patch.dict` on CONDITION_BY_NAME is different:
it mutates the shared dict object rather than rebinding a name, so it would
reach every module either way.
"""

import dataclasses
import io
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

try:
    import numpy as np
    import leduc_ga_demo as demo
    import leduc_core as core
    import leduc_checkpoints as checkpoints
    import leduc_evolution as evolution
    IMPORT_ERROR = None
except ModuleNotFoundError as exc:
    demo = core = checkpoints = evolution = None
    IMPORT_ERROR = exc


@unittest.skipIf(demo is None, f"OpenSpiel is unavailable: {IMPORT_ERROR}")
class MemoryConfigurationTests(unittest.TestCase):
    def test_infoset_count_matches_spec(self):
        self.assertEqual(demo.NUM_INFOSETS, 936)

    def test_memory_windows_and_bin_counts(self):
        m0 = demo.OpponentMemory(0, window=10)
        m1 = demo.OpponentMemory(1, window=10)
        m2 = demo.OpponentMemory(2, window=50)
        self.assertEqual(m0.n_bins, 1)
        self.assertEqual(m1.window, 10)
        self.assertEqual(m1.n_bins, 3)
        self.assertEqual(m2.window, 50)
        self.assertEqual(m2.n_bins, 9)

    def test_memory_window_is_required(self):
        with self.assertRaises(TypeError):
            demo.OpponentMemory(1)
        with self.assertRaises(TypeError):
            demo.TabularBot(1, rng=np.random.default_rng(1))

    def test_conditions_table_matches_spec(self):
        expected = {
            ("M0", 0, 10, False),
            ("M1", 1, 10, False),
            ("M2", 2, 50, False),
            ("M1-long", 1, 50, True),
        }
        actual = {
            (condition.name, condition.memory_level, condition.window,
             condition.supplementary)
            for condition in demo.CONDITIONS
        }
        self.assertEqual(actual, expected)
        self.assertEqual(demo.CONDITION_BY_NAME["M1"].window, 10)
        self.assertEqual(demo.CONDITION_BY_NAME["M1-long"].window, 50)

    def test_memory_level_is_not_a_unique_condition_key(self):
        levels = [condition.memory_level for condition in demo.CONDITIONS]
        self.assertNotEqual(len(set(levels)), len(levels))

    def test_m1_long_has_m1_genome_shape(self):
        m1 = demo.TabularBot(1, 10, rng=np.random.default_rng(1))
        m1_long = demo.TabularBot(1, 50, rng=np.random.default_rng(2))
        self.assertEqual(m1.genome.shape, m1_long.genome.shape)
        self.assertEqual(m1.memory_window, 10)
        self.assertEqual(m1_long.memory_window, 50)

    def test_m1_memory_reaches_high_bin(self):
        memory = demo.OpponentMemory(1, window=10)
        for _ in range(10):
            memory.record_hand(opp_raised=True, opp_folded=False)
        self.assertEqual(memory.current_bin(), 2)

    def test_m2_uses_rolling_50_hand_window(self):
        memory = demo.OpponentMemory(2, window=50)
        for _ in range(60):
            memory.record_hand(opp_raised=True, opp_folded=False)
        self.assertEqual(len(memory.raises), 50)
        self.assertEqual(len(memory.folds), 50)
        self.assertEqual(memory.current_bin(), 6)

    def test_long_window_forgets_more_slowly_than_short(self):
        """A changed opponent behavior makes the two windows observable."""
        m1_condition = demo.CONDITION_BY_NAME["M1"]
        m1_long_condition = demo.CONDITION_BY_NAME["M1-long"]
        m1 = demo.OpponentMemory(m1_condition.memory_level, window=m1_condition.window)
        m1_long = demo.OpponentMemory(
            m1_long_condition.memory_level, window=m1_long_condition.window
        )

        for _ in range(21):
            for memory in (m1, m1_long):
                memory.record_hand(opp_raised=True, opp_folded=False)
        self.assertEqual(m1.current_bin(), 2)
        self.assertEqual(m1_long.current_bin(), 2)

        for _ in range(10):
            for memory in (m1, m1_long):
                memory.record_hand(opp_raised=False, opp_folded=False)
        self.assertEqual(m1.current_bin(), 0)
        self.assertEqual(m1_long.current_bin(), 2)

    def test_play_match_repeats_from_match_seed(self):
        condition = demo.CONDITION_BY_NAME["M1"]
        genome_rng = np.random.default_rng(20)
        shape = (demo.NUM_INFOSETS * 3, demo.NUM_ACTIONS)
        genome_a = genome_rng.normal(size=shape)
        genome_b = genome_rng.normal(size=shape)
        bot_a = demo.TabularBot(1, condition.window, genome=genome_a, rng=np.random.default_rng(21))
        bot_b = demo.TabularBot(1, condition.window, genome=genome_b, rng=np.random.default_rng(22))

        first = demo.play_match(bot_a, bot_b, n_hands=300, rng=np.random.default_rng(7))
        # Draining an unrelated RNG must not perturb the replay: bots hold no
        # play-time RNG state, so the match seed is the only input.
        np.random.default_rng(21).random(100)
        second = demo.play_match(bot_a, bot_b, n_hands=300, rng=np.random.default_rng(7))
        self.assertEqual(first, second)

    def test_common_random_numbers_hold_cards_fixed_across_entrants(self):
        """Different genomes, same match seed -> identical chance schedule."""
        shape = (demo.NUM_INFOSETS, demo.NUM_ACTIONS)
        genome_rng = np.random.default_rng(30)
        opponent = demo.RandomBot()

        sample_chance_action = demo._sample_chance_action  # bind before patching

        def dealt_cards(genome):
            bot = demo.TabularBot(0, 10, genome=genome)
            seen = []

            def spy(outcomes, draw):
                action = sample_chance_action(outcomes, draw)
                seen.append(action)
                return action

            with patch.object(core, "_sample_chance_action", side_effect=spy):
                demo.play_match(bot, opponent, 40, np.random.default_rng(31))
            return seen

        first = dealt_cards(genome_rng.normal(size=shape))
        second = dealt_cards(genome_rng.normal(size=shape))
        # Hands can end before the public card, so compare the common prefix of
        # each hand's deal; the two private cards are always dealt.
        self.assertEqual(first[:2], second[:2])
        self.assertGreater(len(first), 0)

    def test_action_seeds_are_redrawn_every_hand(self):
        """Per-hand reseeding is what stops one divergent decision from
        desynchronizing the streams for the rest of the match. A single
        per-match stream would draw two seeds in total, not two per hand."""
        class RecordingRng:
            def __init__(self, seed):
                self._rng = np.random.default_rng(seed)
                self.integer_shapes = []

            def random(self, *args, **kwargs):
                return self._rng.random(*args, **kwargs)

            def integers(self, *args, **kwargs):
                drawn = self._rng.integers(*args, **kwargs)
                self.integer_shapes.append(np.shape(drawn))
                return drawn

        n_hands = 12
        recorder = RecordingRng(32)
        demo.play_match(demo.RandomBot(), demo.RandomBot(), n_hands, recorder)
        self.assertIn((n_hands, 2), recorder.integer_shapes)

    def test_validation_score_is_fixed_across_generations(self):
        """The learning curve needs a ruler that does not move."""
        bot = demo.TabularBot(0, 10, rng=np.random.default_rng(40))
        self.assertEqual(demo.validation_score(bot, 60),
                         demo.validation_score(bot, 60))
        # ... and it must not depend on the generation's selection seed.
        np.random.default_rng(41).random(1000)
        self.assertEqual(demo.validation_score(bot, 60),
                         demo.validation_score(bot, 60))

    def test_evolve_logs_a_validation_column(self):
        with redirect_stdout(io.StringIO()):
            _, log = demo.evolve(
                demo.CONDITION_BY_NAME["M0"], pop_size=4, generations=2,
                hands_per_eval=20, seed=42, validation_hands=20,
            )
        self.assertTrue(all(len(row) == 4 for row in log))

    def test_validation_seed_is_never_used_for_selection(self):
        selection_seeds = []

        def record(bot_a, bot_b, n_hands, rng):
            selection_seeds.append(rng.random())
            return 0.0

        with patch.object(evolution, "validation_score", return_value=0.0):
            with patch.object(evolution, "play_match", side_effect=record):
                with redirect_stdout(io.StringIO()):
                    demo.evolve(demo.CONDITION_BY_NAME["M0"], pop_size=4,
                                generations=2, hands_per_eval=1, seed=43)
        validation_draw = np.random.default_rng(demo.VALIDATION_SEED).random()
        self.assertNotIn(validation_draw, selection_seeds)

    def test_evolve_uses_shared_match_seed_within_generation(self):
        draws = []

        def record_match_seed(bot_a, bot_b, n_hands, rng):
            draws.append(rng.random())
            return 0.0

        # validation_score is stubbed out: it deliberately uses a different,
        # fixed seed, so it must not be counted among the selection matches.
        with patch.object(evolution, "validation_score", return_value=0.0):
            with patch.object(evolution, "play_match", side_effect=record_match_seed):
                with redirect_stdout(io.StringIO()):
                    demo.evolve(
                        demo.CONDITION_BY_NAME["M0"],
                        pop_size=4,
                        generations=1,
                        hands_per_eval=1,
                        seed=23,
                    )
        self.assertEqual(len(draws), 4)
        self.assertTrue(all(draw == draws[0] for draw in draws))

    def test_evolve_rejects_population_too_small_for_crossover(self):
        with self.assertRaises(ValueError):
            demo.evolve(demo.CONDITION_BY_NAME["M0"], pop_size=3, generations=1)


@unittest.skipIf(demo is None, f"OpenSpiel is unavailable: {IMPORT_ERROR}")
class SerialCoevolutionTests(unittest.TestCase):
    def test_formal_ga_constants_match_spec(self):
        self.assertEqual(demo.FORMAL_POPULATION_SIZE, 30)
        self.assertEqual(demo.FORMAL_ELITISM, 2)
        self.assertEqual(demo.FORMAL_TOURNAMENT_K, 3)
        self.assertEqual(demo.FORMAL_MUTATION_RATE, 0.1)
        self.assertEqual(demo.FORMAL_MUTATION_SIGMA, 0.5)
        self.assertEqual(demo.HOF_CAPACITY, 5)
        self.assertEqual(demo.HOF_CURRENT_SLOTS, 3)
        self.assertEqual(demo.HOF_ARCHIVE_SLOTS, 2)
        self.assertEqual(demo.HOF_SHARED_OPPONENT_COUNT, 5)
        self.assertEqual(demo.HOF_HANDS_PER_OPPONENT, 200)

    def test_hof_rejects_exact_duplicates_and_stays_bounded(self):
        condition = demo.CONDITION_BY_NAME["M0"]
        state = evolution._new_hof_state(condition, seed=900)
        bots = [
            demo.TabularBot(
                0, 10,
                genome=np.full((demo.NUM_INFOSETS, demo.NUM_ACTIONS), value),
            )
            for value in range(6)
        ]
        self.assertTrue(evolution._admit_hof_champion(state, bots[0], 0))
        self.assertFalse(evolution._admit_hof_champion(state, bots[0], 1))
        for generation, bot in enumerate(bots[1:], start=2):
            self.assertTrue(evolution._admit_hof_champion(
                state, bot, generation
            ))
        self.assertEqual(state["distinct_champion_count"], 6)
        self.assertEqual(len(state["seen_fingerprints"]), 6)
        self.assertEqual(len(state["archive_genomes"]), demo.HOF_CAPACITY)
        self.assertEqual(
            len(state["admission_generations"]), demo.HOF_CAPACITY
        )

    def test_hof_early_generations_fill_missing_slots_from_population(self):
        condition = demo.CONDITION_BY_NAME["M0"]
        rng = np.random.default_rng(901)
        population = [
            demo.TabularBot(0, 10, rng=rng) for _ in range(6)
        ]
        state = evolution._new_hof_state(condition, seed=902)
        for expected_current, expected_archive in ((5, 0), (4, 1), (3, 2)):
            current, archive, opponents = evolution._draw_generation_opponents(
                population, 5, rng, True, state
            )
            self.assertEqual(len(current), expected_current)
            self.assertEqual(len(archive), expected_archive)
            self.assertEqual(len(opponents), 5)
            self.assertEqual(len(set(current)), len(current))
            self.assertEqual(len(set(archive)), len(archive))
            if expected_archive < 2:
                evolution._admit_hof_champion(
                    state, population[expected_archive], expected_archive
                )

    def test_hof_checkpoint_replays_and_records_pre_generation_archive(self):
        condition = demo.CONDITION_BY_NAME["M0"]
        with tempfile.TemporaryDirectory() as root:
            with redirect_stdout(io.StringIO()):
                demo.evolve_coevolution_serial(
                    condition, generations=2, shared_opponent_count=5,
                    hands_per_opponent=200, seed=903, population_size=6,
                    validation_hands=5, checkpoint_root=root,
                    hof_enabled=True,
                )
            first = demo.load_generation_checkpoint(
                demo.checkpoint_path(root, condition, 903, 0)
            )
            second = demo.load_generation_checkpoint(
                demo.checkpoint_path(root, condition, 903, 1)
            )
            replayed = demo.re_evaluate_checkpoint(second)

        self.assertTrue(first["hof_enabled"])
        self.assertEqual(len(first["hof_archive_genomes"]), 0)
        self.assertEqual(len(first["current_opponent_indices"]), 5)
        self.assertEqual(len(second["hof_archive_genomes"]), 1)
        self.assertEqual(len(second["current_opponent_indices"]), 4)
        self.assertEqual(len(second["hof_opponent_indices"]), 1)
        np.testing.assert_array_equal(replayed, second["fitness"])

    def test_serial_evaluator_uses_same_match_schedule_for_every_candidate(self):
        population = [demo.RandomBot() for _ in range(3)]
        opponents = [demo.RandomBot() for _ in range(2)]
        match_draws = []

        def record_match(candidate, opponent, hands, rng):
            match_draws.append(rng.random())
            return 0.0

        with patch.object(evolution, "play_match", side_effect=record_match):
            fitness = demo.evaluate_population_serial(
                population, opponents, hands_per_opponent=7,
                rng=np.random.default_rng(100),
            )

        self.assertTrue(np.array_equal(fitness, np.zeros(3)))
        self.assertEqual(len(match_draws), 6)
        self.assertEqual(match_draws[:2], match_draws[2:4])
        self.assertEqual(match_draws[:2], match_draws[4:6])

    def test_serial_evaluator_requires_a_nonempty_shared_set(self):
        with self.assertRaises(ValueError):
            demo.evaluate_population_serial(
                [demo.RandomBot()], [], hands_per_opponent=1,
                rng=np.random.default_rng(1),
            )

    def test_tournament_selection_returns_the_best_drawn_contender(self):
        class FixedTournamentRng:
            @staticmethod
            def choice(*args, **kwargs):
                return np.array([1, 3, 0])

        population = [object() for _ in range(4)]
        fitness = np.array([0.2, 0.4, 0.1, 0.9])
        winner = demo.tournament_select(
            population, fitness, k=3, rng=FixedTournamentRng(),
        )
        self.assertIs(winner, population[3])

    def test_uniform_crossover_keeps_only_parent_gene_values(self):
        parent_a = demo.TabularBot(0, 10, genome=np.zeros((demo.NUM_INFOSETS, 3)))
        parent_b = demo.TabularBot(0, 10, genome=np.ones((demo.NUM_INFOSETS, 3)))
        child = demo.uniform_crossover(parent_a, parent_b, np.random.default_rng(101))
        self.assertEqual(child.shape, parent_a.genome.shape)
        self.assertTrue(np.all((child == 0.0) | (child == 1.0)))
        self.assertIn(0.0, child)
        self.assertIn(1.0, child)

    def test_serial_coevolution_runs_with_shared_population_opponents(self):
        evaluation_calls = []

        def fixed_evaluator(population, shared_opponents, hands_per_opponent, rng):
            evaluation_calls.append((len(population), len(shared_opponents), hands_per_opponent))
            return np.arange(len(population), dtype=float)

        with tempfile.TemporaryDirectory() as checkpoint_root:
            with patch.object(evolution, "evaluate_population_serial", side_effect=fixed_evaluator):
                with patch.object(evolution, "validation_score", return_value=0.0):
                    with redirect_stdout(io.StringIO()):
                        population, log = demo.evolve_coevolution_serial(
                            demo.CONDITION_BY_NAME["M0"],
                            generations=2,
                            shared_opponent_count=2,
                            hands_per_opponent=5,
                            population_size=4,
                            elitism=2,
                            tournament_k=3,
                            seed=102,
                            validation_hands=5,
                            checkpoint_root=checkpoint_root,
                            hof_enabled=False,
                        )

        self.assertEqual(len(population), 4)
        self.assertEqual(evaluation_calls, [(4, 2, 5), (4, 2, 5)])
        self.assertTrue(all(len(row) == 4 for row in log))

    def test_checkpoint_round_trip_reproduces_logged_fitness(self):
        condition = demo.CONDITION_BY_NAME["M1-long"]
        with tempfile.TemporaryDirectory() as checkpoint_root:
            with redirect_stdout(io.StringIO()):
                _, log = demo.evolve_coevolution_serial(
                    condition,
                    generations=1,
                    shared_opponent_count=2,
                    hands_per_opponent=15,
                    population_size=4,
                    elitism=2,
                    tournament_k=3,
                    seed=103,
                    validation_hands=10,
                    checkpoint_root=checkpoint_root,
                    hof_enabled=False,
                )
            path = demo.checkpoint_path(checkpoint_root, condition, 103, 0)
            checkpoint = demo.load_generation_checkpoint(path)
            replayed_fitness = demo.re_evaluate_checkpoint(checkpoint)
            self.assertTrue(path.is_file())
            self.assertEqual(checkpoint["condition_name"], "M1-long")
            self.assertEqual(checkpoint["fitness_log"].shape, (1, 4))
            self.assertTrue(np.array_equal(replayed_fitness, checkpoint["fitness"]))
            self.assertEqual(checkpoint["fitness_log"][0, 1], log[0][1])
            restored = demo.population_from_checkpoint(checkpoint)
            self.assertTrue(all(bot.memory_window == 50 for bot in restored))


@unittest.skipIf(demo is None, f"OpenSpiel is unavailable: {IMPORT_ERROR}")
class MultiprocessingTests(unittest.TestCase):
    """T1: Pool scheduling must never affect the evaluated fitness vector."""

    @staticmethod
    def _population_and_opponents():
        condition = demo.CONDITION_BY_NAME["M0"]
        rng = np.random.default_rng(734)
        population = [
            demo.TabularBot(condition.memory_level, condition.window, rng=rng)
            for _ in range(6)
        ]
        return population, [population[1], population[4]]

    def test_parallel_fitness_matches_serial_for_one_two_and_four_workers(self):
        """Same parent schedule => bit-identical fitness at every worker count."""
        population, opponents = self._population_and_opponents()
        expected = demo.evaluate_population_serial(
            population, opponents, hands_per_opponent=20,
            rng=np.random.default_rng(735),
        )
        for n_workers in (1, 2, 4):
            with self.subTest(n_workers=n_workers):
                actual = demo.evaluate_population_parallel(
                    population, opponents, hands_per_opponent=20,
                    rng=np.random.default_rng(735), n_workers=n_workers,
                )
                np.testing.assert_array_equal(actual, expected)

    def test_parallel_evolution_matches_serial_reference(self):
        """Pool integration preserves the complete short-run GA result."""
        condition = demo.CONDITION_BY_NAME["M0"]
        settings = dict(
            generations=2, shared_opponent_count=2, hands_per_opponent=20,
            seed=736, population_size=6, elitism=2, tournament_k=3,
            validation_hands=20, hof_enabled=False,
        )
        with tempfile.TemporaryDirectory() as serial_root, \
             tempfile.TemporaryDirectory() as parallel_root:
            with redirect_stdout(io.StringIO()):
                serial_population, serial_log = demo.evolve_coevolution_serial(
                    condition, checkpoint_root=serial_root, **settings
                )
                parallel_population, parallel_log = demo.evolve_coevolution_parallel(
                    condition, n_workers=2, checkpoint_root=parallel_root, **settings
                )
            self.assertEqual(serial_log, parallel_log)
            for serial_bot, parallel_bot in zip(serial_population, parallel_population):
                np.testing.assert_array_equal(serial_bot.genome, parallel_bot.genome)
            for generation in range(settings["generations"]):
                serial_checkpoint = demo.load_generation_checkpoint(
                    demo.checkpoint_path(serial_root, condition, settings["seed"], generation)
                )
                parallel_checkpoint = demo.load_generation_checkpoint(
                    demo.checkpoint_path(parallel_root, condition, settings["seed"], generation)
                )
                np.testing.assert_array_equal(
                    serial_checkpoint["fitness"], parallel_checkpoint["fitness"]
                )

    def test_hof_parallel_evolution_matches_serial_reference(self):
        """Archive opponents must not make worker assignment observable."""
        condition = demo.CONDITION_BY_NAME["M0"]
        settings = dict(
            generations=2, shared_opponent_count=5, hands_per_opponent=200,
            seed=905, population_size=6, elitism=2, tournament_k=3,
            validation_hands=5, hof_enabled=True,
        )
        with tempfile.TemporaryDirectory() as serial_root, \
             tempfile.TemporaryDirectory() as parallel_root:
            with redirect_stdout(io.StringIO()):
                serial_population, serial_log = demo.evolve_coevolution_serial(
                    condition, checkpoint_root=serial_root, **settings
                )
                parallel_population, parallel_log = demo.evolve_coevolution_parallel(
                    condition, n_workers=2, checkpoint_root=parallel_root, **settings
                )
            self.assertEqual(serial_log, parallel_log)
            for serial_bot, parallel_bot in zip(serial_population, parallel_population):
                np.testing.assert_array_equal(serial_bot.genome, parallel_bot.genome)
            for generation in range(settings["generations"]):
                serial_checkpoint = self._raw_checkpoint_for_parallel_test(
                    demo.checkpoint_path(
                        serial_root, condition, settings["seed"], generation
                    )
                )
                parallel_checkpoint = self._raw_checkpoint_for_parallel_test(
                    demo.checkpoint_path(
                        parallel_root, condition, settings["seed"], generation
                    )
                )
                for field in sorted(serial_checkpoint):
                    np.testing.assert_array_equal(
                        serial_checkpoint[field], parallel_checkpoint[field]
                    )

    @staticmethod
    def _raw_checkpoint_for_parallel_test(path):
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name].copy() for name in archive.files}

    def test_parallel_m1_long_and_m2_match_their_serial_scores(self):
        """Pickling into workers must preserve each condition's policy shape."""
        for name, seed in (("M1-long", 737), ("M2", 738)):
            with self.subTest(condition=name):
                condition = demo.CONDITION_BY_NAME[name]
                rng = np.random.default_rng(seed)
                population = [
                    demo.TabularBot(condition.memory_level, condition.window, rng=rng)
                    for _ in range(4)
                ]
                opponents = [population[1], population[3]]
                serial = demo.evaluate_population_serial(
                    population, opponents, hands_per_opponent=25,
                    rng=np.random.default_rng(seed + 100),
                )
                parallel = demo.evaluate_population_parallel(
                    population, opponents, hands_per_opponent=25,
                    rng=np.random.default_rng(seed + 100), n_workers=2,
                )
                np.testing.assert_array_equal(parallel, serial)
                self.assertEqual(population[0].memory_window, condition.window)
                self.assertEqual(population[0].n_bins,
                                 demo.MEMORY_BINS[condition.memory_level])


@unittest.skipIf(demo is None, f"OpenSpiel is unavailable: {IMPORT_ERROR}")
class StandingMemoryTests(unittest.TestCase):
    # Scripted bots are deterministic and ignore `rng`, but must still declare
    # it: play_match rejects any bot whose act() signature omits it.
    class RecordingBot:
        def __init__(self, memory_window):
            self.memory_level = 1
            self.memory_window = memory_window
            self.seen_bins = []

        def act(self, state, mem_bin, rng):
            self.seen_bins.append(mem_bin)
            legal = state.legal_actions()
            if 1 in legal:
                return 1
            return int(legal[0])

    class AlwaysRaiseBot:
        memory_level = 0
        memory_window = 10

        def act(self, state, mem_bin, rng):
            legal = state.legal_actions()
            if 2 in legal:
                return 2
            if 1 in legal:
                return 1
            return int(legal[0])

    class AlwaysFoldBot:
        memory_level = 0
        memory_window = 10

        def act(self, state, mem_bin, rng):
            legal = state.legal_actions()
            if 0 in legal:
                return 0
            if 1 in legal:
                return 1
            return int(legal[0])

    class RaiseThenCallBot:
        memory_level = 0
        memory_window = 10

        def __init__(self, raise_hands):
            self.raise_hands = raise_hands
            self.hand_number = 0

        def act(self, state, mem_bin, rng):
            history_len = len(state.history())
            # The bot can be first or second to act because seats alternate.
            if history_len <= 3:
                self.hand_number += 1

            legal = state.legal_actions()
            if self.hand_number <= self.raise_hands and 2 in legal:
                return 2
            if 1 in legal:
                return 1
            return int(legal[0])

    def test_m1_bot_reaches_high_bin_against_always_raise(self):
        learner = self.RecordingBot(memory_window=10)
        opponent = self.AlwaysRaiseBot()
        demo.play_match(learner, opponent, n_hands=15, rng=np.random.default_rng(11))
        self.assertIn(2, learner.seen_bins)

    def test_m1_long_t2_smoke_reaches_high_bin_after_60_hands(self):
        learner = self.RecordingBot(memory_window=50)
        opponent = self.AlwaysRaiseBot()
        demo.play_match(learner, opponent, n_hands=60, rng=np.random.default_rng(12))
        self.assertIn(2, learner.seen_bins)

    def test_m1_long_play_match_forgets_more_slowly_than_m1(self):
        short_learner = self.RecordingBot(memory_window=10)
        long_learner = self.RecordingBot(memory_window=50)
        short_opponent = self.RaiseThenCallBot(raise_hands=22)
        long_opponent = self.RaiseThenCallBot(raise_hands=22)

        demo.play_match(
            short_learner, short_opponent, n_hands=32,
            rng=np.random.default_rng(15),
        )
        demo.play_match(
            long_learner, long_opponent, n_hands=32,
            rng=np.random.default_rng(15),
        )

        self.assertEqual(short_learner.seen_bins[-1], 0)
        self.assertEqual(long_learner.seen_bins[-1], 2)

    def test_self_play_keeps_two_independent_memories(self):
        class TrackingMemory:
            instances = []

            def __init__(self, memory_level, window):
                self.record_count = 0
                self.instances.append(self)

            def current_bin(self):
                return 0

            def record_hand(self, opp_raised, opp_folded):
                self.record_count += 1

        bot = demo.TabularBot(0, 10, rng=np.random.default_rng(13))
        with patch.object(core, "OpponentMemory", TrackingMemory):
            demo.play_match(bot, bot, n_hands=2, rng=np.random.default_rng(14))

        self.assertEqual(len(TrackingMemory.instances), 2)
        self.assertEqual(
            [memory.record_count for memory in TrackingMemory.instances],
            [2, 2],
        )

    def test_play_match_rejects_bot_without_required_rng(self):
        """A bot that forgets `rng` must fail loudly, not fall back silently."""
        class LegacyBot:
            memory_level = 0
            memory_window = 10

            def act(self, state, mem_bin):
                return int(state.legal_actions()[0])

        class OptionalRngBot:
            memory_level = 0
            memory_window = 10

            def __init__(self):
                self.rng = np.random.default_rng(0)

            def act(self, state, mem_bin, rng=None):
                source = self.rng if rng is None else rng
                legal = state.legal_actions()
                return int(legal[source.integers(len(legal))])

        opponent = demo.RandomBot()
        for bot in (LegacyBot(), OptionalRngBot()):
            with self.subTest(bot=type(bot).__name__):
                with self.assertRaises(TypeError):
                    demo.play_match(bot, opponent, 5, np.random.default_rng(0))

    def test_every_bot_in_module_satisfies_the_protocol(self):
        for bot in (demo.RandomBot(),
                    demo.TabularBot(0, 10, rng=np.random.default_rng(0))):
            with self.subTest(bot=type(bot).__name__):
                demo.check_bot_protocol(bot)  # must not raise

    def test_demo_ga_canary_improves_against_scripted_opponents(self):
        # Thresholds and evaluation sizes are calibrated against a deliberately
        # broken pipeline (act() ignoring the genome), so a pass cannot be
        # produced by fitness noise alone. Always-raise needs more hands because
        # its larger pots produce higher per-hand payoff variance.
        condition = demo.CONDITION_BY_NAME["M0"]
        for opponent, seed, hands_per_eval, min_gain in (
            (self.AlwaysFoldBot(), 21, 300, 0.06),
            (self.AlwaysRaiseBot(), 22, 1500, 0.20),
        ):
            with self.subTest(opponent=type(opponent).__name__):
                output = io.StringIO()
                with redirect_stdout(output):
                    _, log = demo.evolve(
                        condition,
                        pop_size=12,
                        generations=10,
                        hands_per_eval=hands_per_eval,
                        seed=seed,
                        opponent=opponent,
                    )
                self.assertGreater(log[-1][2], log[0][2] + min_gain)


@unittest.skipIf(demo is None, f"OpenSpiel is unavailable: {IMPORT_ERROR}")
class CheckpointProvenanceTests(unittest.TestCase):
    """A checkpoint must remember the settings it was produced with."""

    def _write_one(self, root):
        condition = demo.CONDITION_BY_NAME["M1-long"]
        with redirect_stdout(io.StringIO()):
            demo.evolve_coevolution_serial(
                condition, generations=1, shared_opponent_count=2,
                hands_per_opponent=20, seed=3, population_size=6,
                validation_hands=20, checkpoint_root=root, hof_enabled=False,
            )
        return demo.checkpoint_path(root, condition, 3, 0)

    def test_checkpoint_stores_memory_level_and_window(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = demo.load_generation_checkpoint(self._write_one(root))
        self.assertEqual(checkpoint["memory_level"], 1)
        self.assertEqual(checkpoint["memory_window"], 50)

    def test_rebuild_refuses_when_conditions_table_changed(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = demo.load_generation_checkpoint(self._write_one(root))
        original = demo.CONDITION_BY_NAME["M1-long"]
        edited = dataclasses.replace(original, window=40)
        with patch.dict(core.CONDITION_BY_NAME, {"M1-long": edited}):
            with self.assertRaises(ValueError) as caught:
                demo.population_from_checkpoint(checkpoint)
        self.assertIn("condition table changed", str(caught.exception).lower())
        # Unchanged table still rebuilds, with the stored window.
        rebuilt = demo.population_from_checkpoint(checkpoint)
        self.assertEqual(rebuilt[0].memory_window, 50)

    def test_checkpoint_stores_rng_state_and_code_hash(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = demo.load_generation_checkpoint(self._write_one(root))
        self.assertIsNotNone(checkpoint["rng_state"])
        self.assertEqual(checkpoint["code_sha256"], demo.source_sha256())

    def _run(self, root, generations, seed=17):
        condition = demo.CONDITION_BY_NAME["M1"]
        with redirect_stdout(io.StringIO()):
            demo.evolve_coevolution_serial(
                condition, generations=generations, shared_opponent_count=2,
                hands_per_opponent=25, seed=seed, population_size=6,
                validation_hands=25, checkpoint_root=root, hof_enabled=False,
            )
        return condition

    @staticmethod
    def _raw_checkpoint(path) -> dict:
        """Every stored array, verbatim — not the interpreted view."""
        with np.load(pathlib.Path(path), allow_pickle=False) as archive:
            return {name: archive[name].copy() for name in archive.files}

    def test_resume_matches_uninterrupted_run(self):
        """Interrupted + resumed must equal straight-through, bit for bit.

        Comparing only the fitness vectors would be strong evidence but not a
        proof of the resume contract: the log could be rebuilt with a dropped or
        duplicated row, the final genomes could differ, or the validation column
        could drift, and every fitness vector would still match. So compare every
        field of every checkpoint, including `fitness_log`, `rng_state_json` and
        the genomes themselves.
        """
        seed, total, interrupt_after = 17, 4, 2
        with tempfile.TemporaryDirectory() as straight:
            condition = self._run(straight, total, seed)
            expected = [self._raw_checkpoint(
                demo.checkpoint_path(straight, condition, seed, g))
                for g in range(total)]

        with tempfile.TemporaryDirectory() as interrupted:
            self._run(interrupted, interrupt_after, seed)   # "crash"
            with redirect_stdout(io.StringIO()):
                demo.resume_coevolution_serial(
                    demo.checkpoint_path(interrupted, condition, seed,
                                         interrupt_after - 1),
                    generations=total, checkpoint_root=interrupted,
                )
            actual = [self._raw_checkpoint(
                demo.checkpoint_path(interrupted, condition, seed, g))
                for g in range(total)]

        for generation, (want, got) in enumerate(zip(expected, actual)):
            with self.subTest(generation=generation):
                self.assertEqual(set(want), set(got))
                for field in sorted(want):
                    with self.subTest(field=field):
                        np.testing.assert_array_equal(want[field], got[field])

    def test_parallel_resume_matches_uninterrupted_run(self):
        """A Pool-based interruption must retain the serial resume guarantee."""
        condition = demo.CONDITION_BY_NAME["M1-long"]
        seed, total, interrupt_after = 39, 3, 1
        settings = dict(
            shared_opponent_count=2, hands_per_opponent=20, seed=seed,
            population_size=6, validation_hands=20, n_workers=2,
            hof_enabled=False,
        )
        with tempfile.TemporaryDirectory() as straight:
            with redirect_stdout(io.StringIO()):
                demo.evolve_coevolution_parallel(
                    condition, generations=total, checkpoint_root=straight, **settings
                )
            expected = [self._raw_checkpoint(
                demo.checkpoint_path(straight, condition, seed, generation))
                for generation in range(total)]

        with tempfile.TemporaryDirectory() as interrupted:
            with redirect_stdout(io.StringIO()):
                demo.evolve_coevolution_parallel(
                    condition, generations=interrupt_after,
                    checkpoint_root=interrupted, **settings
                )
                demo.resume_coevolution_parallel(
                    demo.checkpoint_path(interrupted, condition, seed,
                                         interrupt_after - 1),
                    generations=total, n_workers=2, checkpoint_root=interrupted,
                )
            actual = [self._raw_checkpoint(
                demo.checkpoint_path(interrupted, condition, seed, generation))
                for generation in range(total)]

        for generation, (want, got) in enumerate(zip(expected, actual)):
            with self.subTest(generation=generation):
                self.assertEqual(set(want), set(got))
                for field in sorted(want):
                    with self.subTest(field=field):
                        np.testing.assert_array_equal(want[field], got[field])

    def test_hof_resume_matches_uninterrupted_run_field_by_field(self):
        condition = demo.CONDITION_BY_NAME["M0"]
        seed, total, interrupt_after = 904, 4, 2

        def fixed_evaluator(population, shared_opponents, hands, rng):
            return np.arange(len(population), dtype=float)

        settings = dict(
            shared_opponent_count=5, hands_per_opponent=200, seed=seed,
            population_size=6, validation_hands=5, hof_enabled=True,
        )
        with patch.object(evolution, "evaluate_population_serial",
                          side_effect=fixed_evaluator), \
             patch.object(evolution, "validation_score", return_value=0.0):
            with tempfile.TemporaryDirectory() as straight:
                with redirect_stdout(io.StringIO()):
                    demo.evolve_coevolution_serial(
                        condition, generations=total,
                        checkpoint_root=straight, **settings
                    )
                expected = [self._raw_checkpoint(
                    demo.checkpoint_path(straight, condition, seed, generation))
                    for generation in range(total)]

            with tempfile.TemporaryDirectory() as interrupted:
                with redirect_stdout(io.StringIO()):
                    demo.evolve_coevolution_serial(
                        condition, generations=interrupt_after,
                        checkpoint_root=interrupted, **settings
                    )
                    demo.resume_coevolution_serial(
                        demo.checkpoint_path(
                            interrupted, condition, seed, interrupt_after - 1
                        ),
                        generations=total, checkpoint_root=interrupted,
                    )
                actual = [self._raw_checkpoint(
                    demo.checkpoint_path(interrupted, condition, seed, generation))
                    for generation in range(total)]

        for generation, (want, got) in enumerate(zip(expected, actual)):
            with self.subTest(generation=generation):
                self.assertEqual(set(want), set(got))
                for field in sorted(want):
                    with self.subTest(field=field):
                        np.testing.assert_array_equal(want[field], got[field])

    def test_resume_reproduces_final_population_and_validation_log(self):
        """The returned population and log, not just what was written to disk."""
        seed, total, interrupt_after = 29, 4, 2
        with tempfile.TemporaryDirectory() as straight:
            condition = demo.CONDITION_BY_NAME["M1"]
            with redirect_stdout(io.StringIO()):
                expected_population, expected_log = demo.evolve_coevolution_serial(
                    condition, generations=total, shared_opponent_count=2,
                    hands_per_opponent=25, seed=seed, population_size=6,
                    validation_hands=25, checkpoint_root=straight,
                    hof_enabled=False,
                )

        with tempfile.TemporaryDirectory() as interrupted:
            self._run(interrupted, interrupt_after, seed)
            with redirect_stdout(io.StringIO()):
                actual_population, actual_log = demo.resume_coevolution_serial(
                    demo.checkpoint_path(interrupted, condition, seed,
                                         interrupt_after - 1),
                    generations=total, checkpoint_root=interrupted,
                )

        self.assertEqual(len(expected_log), len(actual_log))
        np.testing.assert_array_equal(np.asarray(expected_log, dtype=float),
                                      np.asarray(actual_log, dtype=float))
        self.assertEqual(len(expected_population), len(actual_population))
        for index, (want, got) in enumerate(zip(expected_population,
                                                actual_population)):
            with self.subTest(individual=index):
                np.testing.assert_array_equal(want.genome, got.genome)
                self.assertEqual(want.memory_window, got.memory_window)

    def test_checkpoint_records_environment_and_resume_warns_on_drift(self):
        with tempfile.TemporaryDirectory() as root:
            condition = self._run(root, 1, seed=31)
            path = demo.checkpoint_path(root, condition, 31, 0)
            checkpoint = demo.load_generation_checkpoint(path)
            self.assertEqual(checkpoint["environment"],
                             demo.environment_fingerprint())
            drifted = dict(checkpoint["environment"], numpy="0.0.0-not-real")
            with patch.object(evolution, "environment_fingerprint",
                              return_value=drifted):
                with self.assertWarns(RuntimeWarning):
                    with redirect_stdout(io.StringIO()):
                        demo.resume_coevolution_serial(
                            path, generations=2, checkpoint_root=root)

    def test_resume_refuses_a_target_that_would_run_nothing(self):
        """Resuming gen 1 with generations=1 must fail, not return a stub."""
        with tempfile.TemporaryDirectory() as root:
            condition = self._run(root, 2, seed=37)
            path = demo.checkpoint_path(root, condition, 37, 1)
            for target in (0, 1):
                with self.subTest(generations=target):
                    with self.assertRaises(ValueError) as caught:
                        demo.resume_coevolution_serial(path, generations=target,
                                                       checkpoint_root=root)
                    self.assertIn("resume nothing", str(caught.exception))
            # One more than the checkpoint's generation is the smallest valid ask.
            with redirect_stdout(io.StringIO()):
                _, log = demo.resume_coevolution_serial(path, generations=2,
                                                        checkpoint_root=root)
            self.assertEqual([int(row[0]) for row in log], [0, 1])

    def test_resume_refuses_when_source_changed(self):
        with tempfile.TemporaryDirectory() as root:
            condition = self._run(root, 1, seed=19)
            path = demo.checkpoint_path(root, condition, 19, 0)
            with patch.object(evolution, "source_sha256", return_value="deadbeef" * 8):
                with self.assertRaises(ValueError) as caught:
                    demo.resume_coevolution_serial(path, generations=2,
                                                   checkpoint_root=root)
            self.assertIn("no single code version", str(caught.exception))

    def test_default_checkpoint_root_is_outside_cloud_sync(self):
        self.assertFalse(demo.warn_if_cloud_synced(demo.DEFAULT_CHECKPOINT_ROOT))

    def test_cloud_synced_root_warns(self):
        with self.assertWarns(RuntimeWarning):
            demo.warn_if_cloud_synced(pathlib.Path.home() / "OneDrive" / "runs")


if __name__ == "__main__":
    unittest.main()
