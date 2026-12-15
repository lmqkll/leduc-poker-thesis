"""Fitness evaluation, GA operators, and the serial co-evolutionary loop.

Split out of `leduc_ga_demo.py` on 2026-08-08 with no behavioural change.
Parallel evaluation will be added here, and its worker function must live at
this module's top level so that Windows `spawn` can pickle it by reference.
"""

import copy
import hashlib
import multiprocessing as mp
import warnings
from pathlib import Path

import numpy as np

from leduc_core import (
    CONDITION_BY_NAME,
    MEMORY_BINS,
    NUM_ACTIONS,
    NUM_INFOSETS,
    CONDITIONS,
    MemoryCondition,
    OpponentMemory,
    RandomBot,
    TabularBot,
    play_match,
)
from leduc_checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    DEFAULT_CHECKPOINT_ROOT,
    checkpoint_path,
    environment_fingerprint,
    load_generation_checkpoint,
    population_from_checkpoint,
    save_generation_checkpoint,
    source_sha256,
    warn_if_cloud_synced,
)

# ---------------------------------------------------------------------------
# 5. Minimal GA and serial formal-GA reference path
# ---------------------------------------------------------------------------

# Frozen forever, and never used for selection. Changing it invalidates
# cross-run comparison of every learning curve already logged.
VALIDATION_SEED = 90_000


def validation_score(bot, hands: int, opponent=None,
                     seed: int = VALIDATION_SEED) -> float:
    """Score `bot` against a stationary yardstick on a frozen seed set.

    Why this exists: selection seeds are re-drawn every generation (so the GA
    cannot overfit one sample of deals), which means consecutive points of the
    training-fitness series differ in deal difficulty as well as in skill. In
    the real co-evolutionary pipeline the opponent set moves too, so that series
    has two moving parts and its SHAPE carries no information. T4 asks for curve
    shape, so it needs a fixed ruler: same seed set, same stationary opponent,
    every generation. Cost is one match per generation regardless of population
    size, so this can be run at many more hands than a fitness evaluation.
    """
    opponent = RandomBot() if opponent is None else opponent
    return play_match(bot, opponent, hands, np.random.default_rng(seed))


# These are the frozen GA settings from spec section 3. The pilot decides only
# the number of shared opponents and the hands allocated to each one, so those
# are explicit arguments to evolve_coevolution_serial rather than hidden here.
FORMAL_POPULATION_SIZE = 30
FORMAL_ELITISM = 2
FORMAL_TOURNAMENT_K = 3
FORMAL_MUTATION_RATE = 0.1
FORMAL_MUTATION_SIGMA = 0.5

# Pilot-triggered and frozen on 2026-08-10. The launcher/pilot must opt in
# explicitly so small diagnostic runs can still exercise the non-HOF reference
# path without pretending to be formal runs.
HOF_CAPACITY = 5
HOF_CURRENT_SLOTS = 3
HOF_ARCHIVE_SLOTS = 2
HOF_SHARED_OPPONENT_COUNT = HOF_CURRENT_SLOTS + HOF_ARCHIVE_SLOTS
HOF_HANDS_PER_OPPONENT = 200
HOF_RNG_TAG = 0x484F46  # ASCII "HOF", stable across processes and platforms.


def _genome_fingerprint(genome: np.ndarray) -> str:
    """Stable exact-genome key; canonicalize signed zero first."""
    canonical = np.ascontiguousarray(genome).copy()
    canonical[canonical == 0.0] = 0.0
    return hashlib.sha256(canonical.view(np.uint8)).hexdigest()


def _new_hof_state(condition: MemoryCondition, seed: int) -> dict:
    shape = (
        NUM_INFOSETS * MEMORY_BINS[condition.memory_level],
        NUM_ACTIONS,
    )
    return {
        "archive_genomes": np.empty((0, *shape), dtype=float),
        "admission_generations": np.empty(0, dtype=np.int64),
        "seen_fingerprints": [],
        "distinct_champion_count": 0,
        "rng": np.random.default_rng(np.random.SeedSequence([seed, HOF_RNG_TAG])),
    }


def _restore_hof_state(checkpoint: dict) -> dict:
    rng = np.random.default_rng()
    if checkpoint["hof_rng_state"] is None:
        raise ValueError("HOF checkpoint carries no HOF RNG state")
    rng.bit_generator.state = checkpoint["hof_rng_state"]
    return {
        "archive_genomes": checkpoint["hof_archive_genomes"].copy(),
        "admission_generations": checkpoint[
            "hof_archive_admission_generations"
        ].copy(),
        "seen_fingerprints": list(checkpoint["hof_seen_fingerprints"]),
        "distinct_champion_count": checkpoint["hof_distinct_champion_count"],
        "rng": rng,
    }


def _admit_hof_champion(hof_state: dict, champion: TabularBot,
                        generation: int) -> bool:
    """Admit one distinct champion using bounded reservoir sampling."""
    fingerprint = _genome_fingerprint(champion.genome)
    if fingerprint in hof_state["seen_fingerprints"]:
        return False

    hof_state["seen_fingerprints"].append(fingerprint)
    hof_state["distinct_champion_count"] += 1
    count = hof_state["distinct_champion_count"]
    genomes = hof_state["archive_genomes"]
    generations = hof_state["admission_generations"]
    if len(genomes) < HOF_CAPACITY:
        hof_state["archive_genomes"] = np.concatenate(
            [genomes, champion.genome[None, ...].copy()], axis=0
        )
        hof_state["admission_generations"] = np.append(generations, generation)
        return True

    reservoir_index = int(hof_state["rng"].integers(count))
    if reservoir_index < HOF_CAPACITY:
        genomes[reservoir_index] = champion.genome
        generations[reservoir_index] = generation
    return True


def _draw_generation_opponents(population, shared_opponent_count: int, rng,
                               hof_enabled: bool, hof_state: dict | None):
    if not hof_enabled:
        current_indices = rng.choice(
            len(population), size=shared_opponent_count, replace=False
        )
        return list(current_indices), [], [
            population[int(index)] for index in current_indices
        ]

    archive_size = len(hof_state["archive_genomes"])
    archive_count = min(HOF_ARCHIVE_SLOTS, archive_size)
    current_count = HOF_SHARED_OPPONENT_COUNT - archive_count
    current_indices = rng.choice(
        len(population), size=current_count, replace=False
    )
    if archive_count:
        archive_indices = hof_state["rng"].choice(
            archive_size, size=archive_count, replace=False
        )
    else:
        archive_indices = np.empty(0, dtype=np.int64)
    opponents = [population[int(index)] for index in current_indices]
    opponents.extend(
        TabularBot(
            population[0].memory_level,
            population[0].memory_window,
            genome=hof_state["archive_genomes"][int(index)].copy(),
        )
        for index in archive_indices
    )
    return list(current_indices), list(archive_indices), opponents


# These globals belong to a spawned worker only. The parent creates the shared
# opponents and the complete match-seed schedule before opening the Pool; a
# worker therefore has no freedom to change the experiment's randomness.
_WORKER_SHARED_OPPONENTS = None
_WORKER_HANDS_PER_OPPONENT = None
_WORKER_MATCH_SEEDS = None
_WORKER_RNG = None


def _initialize_evaluation_worker(shared_opponents, hands_per_opponent,
                                  match_seeds, worker_seed_values,
                                  worker_slot_counter) -> None:
    """Load OpenSpiel in one spawned worker and install its fixed job context."""
    global _WORKER_SHARED_OPPONENTS, _WORKER_HANDS_PER_OPPONENT
    global _WORKER_MATCH_SEEDS, _WORKER_RNG

    # The Value assigns distinct SeedSequence.spawn() children independent of
    # Windows' process identifiers. This RNG is deliberately not used for game
    # play: all game randomness was already scheduled by the parent.
    with worker_slot_counter.get_lock():
        slot = worker_slot_counter.value
        worker_slot_counter.value += 1
    if slot >= len(worker_seed_values):
        raise RuntimeError("Pool started more workers than it was configured for")
    _WORKER_RNG = np.random.default_rng(int(worker_seed_values[slot]))

    # pyspiel game objects are not picklable. Every spawned worker owns its own
    # Leduc instance; no game object ever crosses the process boundary.
    import pyspiel
    import leduc_core
    leduc_core.GAME = pyspiel.load_game("leduc_poker")

    _WORKER_SHARED_OPPONENTS = shared_opponents
    _WORKER_HANDS_PER_OPPONENT = hands_per_opponent
    _WORKER_MATCH_SEEDS = match_seeds


def _validate_evaluation_inputs(population, shared_opponents,
                                hands_per_opponent: int) -> None:
    if not population:
        raise ValueError("Population must not be empty")
    if not shared_opponents:
        raise ValueError("Shared opponent set must not be empty")
    if hands_per_opponent <= 0:
        raise ValueError("hands_per_opponent must be positive")


def _draw_match_seeds(shared_opponents, rng) -> np.ndarray:
    """Create the parent-owned common-random-number schedule for one generation."""
    return rng.integers(
        0, np.iinfo(np.uint64).max, size=len(shared_opponents), dtype=np.uint64
    )


def _score_candidate(candidate, shared_opponents, hands_per_opponent: int,
                     match_seeds: np.ndarray) -> float:
    scores = [
        play_match(
            candidate, opponent, hands_per_opponent,
            np.random.default_rng(int(match_seed)),
        )
        for opponent, match_seed in zip(shared_opponents, match_seeds)
    ]
    return float(np.mean(scores))


def _evaluate_candidate_in_worker(candidate) -> float:
    """Evaluate one candidate against the worker's parent-supplied schedule."""
    if _WORKER_SHARED_OPPONENTS is None:
        raise RuntimeError("Evaluation worker was not initialized")
    return _score_candidate(
        candidate, _WORKER_SHARED_OPPONENTS, _WORKER_HANDS_PER_OPPONENT,
        _WORKER_MATCH_SEEDS,
    )

def re_evaluate_checkpoint(checkpoint: dict) -> np.ndarray:
    """Recompute the stored generation's fitness for checkpoint check A2."""
    population = population_from_checkpoint(checkpoint)
    current_indices = checkpoint["current_opponent_indices"]
    if current_indices.ndim != 1 or len(current_indices) == 0:
        raise ValueError("Checkpoint current_opponent_indices must be non-empty")
    if np.any(current_indices < 0) or np.any(current_indices >= len(population)):
        raise ValueError("Checkpoint current_opponent_indices are out of range")
    shared_opponents = [population[int(index)] for index in current_indices]
    archive_indices = checkpoint["hof_opponent_indices"]
    archive = checkpoint["hof_archive_genomes"]
    if np.any(archive_indices < 0) or np.any(archive_indices >= len(archive)):
        raise ValueError("Checkpoint HOF opponent indices are out of range")
    shared_opponents.extend(
        TabularBot(
            checkpoint["memory_level"], checkpoint["memory_window"],
            genome=archive[int(index)].copy(),
        )
        for index in archive_indices
    )
    if len(shared_opponents) != checkpoint["shared_opponent_count"]:
        raise ValueError("Checkpoint opponent components do not match shared count")
    return evaluate_population_serial(
        population, shared_opponents, checkpoint["hands_per_opponent"],
        np.random.default_rng(checkpoint["evaluation_seed"]),
    )


def evaluate_population_serial(population, shared_opponents,
                               hands_per_opponent: int, rng) -> np.ndarray:
    """Score every individual against one fixed, shared opponent set.

    ``rng`` draws one match seed per shared opponent. Every candidate is then
    given a fresh RNG built from that same seed, so all candidates face an
    identical card and action-randomness schedule against a given opponent
    (common random numbers). This is the serial reference implementation that
    the later multiprocessing evaluator must reproduce element-for-element.
    """
    _validate_evaluation_inputs(population, shared_opponents, hands_per_opponent)
    match_seeds = _draw_match_seeds(shared_opponents, rng)
    return np.asarray([
        _score_candidate(candidate, shared_opponents, hands_per_opponent, match_seeds)
        for candidate in population
    ])


def evaluate_population_parallel(population, shared_opponents,
                                 hands_per_opponent: int, rng,
                                 n_workers: int) -> np.ndarray:
    """Parallel counterpart of :func:`evaluate_population_serial`.

    The parent creates the match schedule before creating the Pool and sends it
    unchanged to every worker. Consequently the result is element-for-element
    identical to the serial evaluator for the same inputs and RNG state;
    ``n_workers`` changes only wall-clock time.
    """
    _validate_evaluation_inputs(population, shared_opponents, hands_per_opponent)
    if n_workers <= 0:
        raise ValueError("n_workers must be positive")

    # Draw this first, before any worker-only setup randomness, so serial and
    # parallel evaluators receive identical common-random-number schedules.
    match_seeds = _draw_match_seeds(shared_opponents, rng)

    # T1 requires independent worker roots. They are intentionally isolated
    # from evaluation randomness; changing worker count must not change fitness.
    worker_root_seed = int(rng.integers(0, np.iinfo(np.uint64).max,
                                        dtype=np.uint64))
    worker_children = np.random.SeedSequence(worker_root_seed).spawn(n_workers)
    worker_seed_values = tuple(
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in worker_children
    )

    context = mp.get_context("spawn")
    worker_slot_counter = context.Value("i", 0)
    with context.Pool(
        processes=n_workers,
        initializer=_initialize_evaluation_worker,
        initargs=(
            shared_opponents, hands_per_opponent, match_seeds,
            worker_seed_values, worker_slot_counter,
        ),
    ) as pool:
        fitness = pool.map(_evaluate_candidate_in_worker, population)
    return np.asarray(fitness)


def tournament_select(population, fitness: np.ndarray, k: int, rng):
    """Return the highest-fitness individual from a k-way tournament."""
    if not 1 <= k <= len(population):
        raise ValueError(f"Tournament k must be in [1, {len(population)}], got {k}")
    contenders = rng.choice(len(population), size=k, replace=False)
    winner = contenders[np.argmax(fitness[contenders])]
    return population[int(winner)]


def uniform_crossover(parent_a: TabularBot, parent_b: TabularBot, rng) -> np.ndarray:
    """Choose each genome entry independently from one of two parents."""
    if parent_a.genome.shape != parent_b.genome.shape:
        raise ValueError("Parents must have matching genome shapes")
    mask = rng.random(parent_a.genome.shape) < 0.5
    return np.where(mask, parent_a.genome, parent_b.genome)


def mutate_genome(genome: np.ndarray, mutation_rate: float,
                  mutation_sigma: float, rng) -> np.ndarray:
    """Apply independent zero-mean Gaussian mutation to genome entries."""
    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be in [0, 1]")
    if mutation_sigma < 0.0:
        raise ValueError("mutation_sigma must be non-negative")
    mutation_mask = rng.random(genome.shape) < mutation_rate
    return genome + mutation_mask * rng.normal(0, mutation_sigma, genome.shape)


def evolve_coevolution_serial(
        condition: MemoryCondition, generations: int,
        shared_opponent_count: int, hands_per_opponent: int, seed: int = 0,
        population_size: int = FORMAL_POPULATION_SIZE,
        elitism: int = FORMAL_ELITISM,
        tournament_k: int = FORMAL_TOURNAMENT_K,
        mutation_rate: float = FORMAL_MUTATION_RATE,
        mutation_sigma: float = FORMAL_MUTATION_SIGMA,
        validation_hands: int = 2000, checkpoint_root=None,
        hof_enabled: bool = True,
        _resume: dict | None = None, _evaluator=None):
    """Run the spec GA with the serial reference fitness evaluator.

    Fitness is the mean payoff across ``shared_opponent_count`` population
    members sampled once per generation, with ``hands_per_opponent`` hands per
    member. Their product is the pilot-frozen fitness budget (about 1,000
    hands in the current spec); it is intentionally not hard-coded here.

    Returns the final population and log rows of
    ``(generation, best_fitness, mean_fitness, validation_score)``.
    """
    evaluator = evaluate_population_serial if _evaluator is None else _evaluator
    if generations <= 0:
        raise ValueError("generations must be positive")
    if not 1 <= shared_opponent_count <= population_size:
        raise ValueError(
            "shared_opponent_count must be between 1 and population_size"
        )
    if not 1 <= elitism < population_size:
        raise ValueError("elitism must be between 1 and population_size - 1")
    if not 1 <= tournament_k <= population_size:
        raise ValueError("tournament_k must be between 1 and population_size")
    if validation_hands <= 0:
        raise ValueError("validation_hands must be positive")
    if hof_enabled and (
        shared_opponent_count != HOF_SHARED_OPPONENT_COUNT
        or hands_per_opponent != HOF_HANDS_PER_OPPONENT
    ):
        raise ValueError(
            "Frozen HOF runs require exactly 5 shared opponents x 200 hands"
        )

    checkpoint_root = (DEFAULT_CHECKPOINT_ROOT if checkpoint_root is None
                       else Path(checkpoint_root).expanduser())
    warn_if_cloud_synced(checkpoint_root)

    level = condition.memory_level
    window = condition.window

    if _resume is None:
        rng = np.random.default_rng(seed)
        population = [
            TabularBot(level, window, rng=rng) for _ in range(population_size)
        ]
        log = []
        start_generation = 0
        hof_state = _new_hof_state(condition, seed) if hof_enabled else None
    else:
        rng = np.random.default_rng()
        rng.bit_generator.state = _resume["rng_state"]
        population = _resume["population"]
        log = list(_resume["log"])
        start_generation = _resume["start_generation"]
        hof_state = _resume.get("hof_state")
        if hof_enabled and hof_state is None:
            raise ValueError("HOF resume state is missing")

    for generation in range(start_generation, generations):
        # Captured before this generation consumes anything from `rng`, so a
        # resume that restores it re-runs this generation identically.
        rng_state = copy.deepcopy(rng.bit_generator.state)
        hof_rng_state = (
            copy.deepcopy(hof_state["rng"].bit_generator.state)
            if hof_enabled else None
        )
        archive_genomes = (
            hof_state["archive_genomes"].copy() if hof_enabled
            else np.empty((0, *population[0].genome.shape), dtype=float)
        )
        archive_admission_generations = (
            hof_state["admission_generations"].copy() if hof_enabled
            else np.empty(0, dtype=np.int64)
        )
        current_indices, hof_indices, shared_opponents = _draw_generation_opponents(
            population, shared_opponent_count, rng, hof_enabled, hof_state
        )
        evaluation_seed = int(
            rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64)
        )
        fitness = evaluator(
            population, shared_opponents, hands_per_opponent,
            np.random.default_rng(evaluation_seed),
        )
        order = np.argsort(fitness)[::-1]
        validation = validation_score(population[order[0]], validation_hands)
        log.append((generation, fitness.max(), fitness.mean(), validation))
        save_generation_checkpoint(
            checkpoint_root, condition, seed, generation, population, fitness, log,
            evaluation_seed, np.asarray(current_indices), hands_per_opponent, elitism,
            tournament_k, mutation_rate, mutation_sigma, validation_hands,
            rng_state=rng_state,
            hof_enabled=hof_enabled,
            shared_opponent_count=shared_opponent_count,
            current_opponent_indices=np.asarray(current_indices, dtype=np.int64),
            hof_opponent_indices=np.asarray(hof_indices, dtype=np.int64),
            hof_archive_genomes=archive_genomes,
            hof_archive_admission_generations=archive_admission_generations,
            hof_seen_fingerprints=(
                list(hof_state["seen_fingerprints"]) if hof_enabled else []
            ),
            hof_distinct_champion_count=(
                hof_state["distinct_champion_count"] if hof_enabled else 0
            ),
            hof_rng_state=hof_rng_state,
            hof_capacity=HOF_CAPACITY if hof_enabled else 0,
            hof_current_slots=HOF_CURRENT_SLOTS if hof_enabled else 0,
            hof_archive_slots=HOF_ARCHIVE_SLOTS if hof_enabled else 0,
        )
        print(f"  gen {generation:2d}  best {fitness.max():+.3f}  "
              f"mean {fitness.mean():+.3f}  validation {validation:+.3f}")

        # There is no reason to create an unscored child generation after the
        # final evaluation. Returning the final evaluated population makes the
        # checkpoint and the function result describe the same generation.
        if generation == generations - 1:
            break

        # Generation g's champion first becomes an opponent in g+1.
        if hof_enabled:
            _admit_hof_champion(
                hof_state, population[int(order[0])], generation
            )

        # Keep the two best genomes unchanged; every other child uses the
        # frozen k=3 tournament, uniform crossover, and Gaussian mutation.
        next_population = [population[int(index)] for index in order[:elitism]]
        while len(next_population) < population_size:
            parent_a = tournament_select(population, fitness, tournament_k, rng)
            parent_b = tournament_select(population, fitness, tournament_k, rng)
            child = uniform_crossover(parent_a, parent_b, rng)
            child = mutate_genome(child, mutation_rate, mutation_sigma, rng)
            next_population.append(
                TabularBot(level, window, genome=child, rng=rng)
            )
        population = next_population
    return population, log


def evolve_coevolution_parallel(
        condition: MemoryCondition, generations: int,
        shared_opponent_count: int, hands_per_opponent: int, n_workers: int,
        seed: int = 0, population_size: int = FORMAL_POPULATION_SIZE,
        elitism: int = FORMAL_ELITISM,
        tournament_k: int = FORMAL_TOURNAMENT_K,
        mutation_rate: float = FORMAL_MUTATION_RATE,
        mutation_sigma: float = FORMAL_MUTATION_SIGMA,
        validation_hands: int = 2000, checkpoint_root=None,
        hof_enabled: bool = True,
        _resume: dict | None = None):
    """Run the frozen GA with Pool-based fitness evaluation across individuals."""
    if n_workers <= 0:
        raise ValueError("n_workers must be positive")

    def parallel_evaluator(population, shared_opponents, hands, rng):
        return evaluate_population_parallel(
            population, shared_opponents, hands, rng, n_workers=n_workers
        )

    return evolve_coevolution_serial(
        condition, generations, shared_opponent_count, hands_per_opponent,
        seed=seed, population_size=population_size, elitism=elitism,
        tournament_k=tournament_k, mutation_rate=mutation_rate,
        mutation_sigma=mutation_sigma, validation_hands=validation_hands,
        checkpoint_root=checkpoint_root, hof_enabled=hof_enabled, _resume=_resume,
        _evaluator=parallel_evaluator,
    )


def resume_coevolution_serial(checkpoint_file, generations: int,
                              checkpoint_root=None, strict_code_hash: bool = True,
                              _evaluator=None):
    """Continue a run from a checkpoint, bit-identically to an uninterrupted run.

    The checkpoint's generation is re-run (its evaluation is repeated), because
    the stored RNG state is the one from before that generation drew anything.
    Verified by `test_resume_matches_uninterrupted_run`: resuming at generation g
    and running to N produces the same fitness vectors as running 0..N straight
    through.

    `strict_code_hash` refuses to resume a run whose checkpoints were written by
    different source code. Silently continuing across an edit would produce a
    single `runs/` directory that no single version of the GA can reproduce.
    """
    checkpoint = load_generation_checkpoint(checkpoint_file)
    if checkpoint["rng_state"] is None:
        raise ValueError(
            "Checkpoint carries no RNG state and cannot be resumed exactly; "
            "it can still be re-evaluated for check A2."
        )
    current_hash = source_sha256()
    if (strict_code_hash and checkpoint["code_sha256"] not in ("unavailable", current_hash)):
        raise ValueError(
            f"Checkpoint was written by source {checkpoint['code_sha256'][:12]}… "
            f"but this module is {current_hash[:12]}…. Resuming would produce a "
            "run directory that no single code version reproduces. Pass "
            "strict_code_hash=False only if the edit provably cannot affect the GA."
        )

    current_environment = environment_fingerprint()
    drifted = {key: (was, current_environment.get(key))
               for key, was in checkpoint["environment"].items()
               if current_environment.get(key) != was}
    if drifted:
        warnings.warn(
            "Resuming under a different environment than the checkpoint was "
            "written in: "
            + "; ".join(f"{k} {was} -> {now}" for k, (was, now) in drifted.items())
            + ". This pipeline has measured cross-environment agreement "
              "(checks.md C1), so this is a flag to record, not a stop.",
            RuntimeWarning, stacklevel=2,
        )

    # The loop runs range(checkpoint.generation, generations). Passing a target
    # at or below the checkpoint's own generation makes that range empty, so the
    # function would return a truncated log and an unchanged population without
    # any error -- a silent no-op that looks like a completed resume.
    if generations <= checkpoint["generation"]:
        raise ValueError(
            f"generations={generations} would resume nothing: this checkpoint is "
            f"generation {checkpoint['generation']}, so the target must be at "
            f"least {checkpoint['generation'] + 1}."
        )

    condition = CONDITION_BY_NAME[checkpoint["condition_name"]]
    population = population_from_checkpoint(checkpoint)
    if checkpoint["hof_enabled"]:
        if (
            checkpoint["hof_capacity"] != HOF_CAPACITY
            or checkpoint["hof_current_slots"] != HOF_CURRENT_SLOTS
            or checkpoint["hof_archive_slots"] != HOF_ARCHIVE_SLOTS
        ):
            raise ValueError("Checkpoint HOF constants differ from the frozen code")
        hof_state = _restore_hof_state(checkpoint)
    else:
        hof_state = None
    # Rows for generations strictly before the checkpoint's own generation: the
    # stored log already contains this generation's row, which is about to be
    # recomputed and appended again.
    log = [tuple(row) for row in checkpoint["fitness_log"]
           if int(row[0]) < checkpoint["generation"]]
    return evolve_coevolution_serial(
        condition,
        generations=generations,
        shared_opponent_count=checkpoint["shared_opponent_count"],
        hands_per_opponent=checkpoint["hands_per_opponent"],
        seed=checkpoint["run_seed"],
        population_size=checkpoint["population_size"],
        elitism=checkpoint["elitism"],
        tournament_k=checkpoint["tournament_k"],
        mutation_rate=checkpoint["mutation_rate"],
        mutation_sigma=checkpoint["mutation_sigma"],
        validation_hands=checkpoint["validation_hands"],
        hof_enabled=checkpoint["hof_enabled"],
        checkpoint_root=checkpoint_root,
        _resume={
            "rng_state": checkpoint["rng_state"],
            "population": population,
            "log": log,
            "start_generation": checkpoint["generation"],
            "hof_state": hof_state,
        },
        _evaluator=_evaluator,
    )


def resume_coevolution_parallel(checkpoint_file, generations: int,
                                 n_workers: int, checkpoint_root=None,
                                 strict_code_hash: bool = True):
    """Resume a parallel run without changing its deterministic result."""
    if n_workers <= 0:
        raise ValueError("n_workers must be positive")

    def parallel_evaluator(population, shared_opponents, hands, rng):
        return evaluate_population_parallel(
            population, shared_opponents, hands, rng, n_workers=n_workers
        )

    return resume_coevolution_serial(
        checkpoint_file, generations, checkpoint_root=checkpoint_root,
        strict_code_hash=strict_code_hash, _evaluator=parallel_evaluator,
    )


def evolve(condition: MemoryCondition, pop_size=12, generations=8,
           hands_per_eval=300, mutation_rate=0.1, mutation_sigma=0.5,
           seed=0, opponent=None, validation_hands=None):
    """Log rows are (generation, best_fitness, mean_fitness, validation_score).

    Read progress off the validation column, never off the fitness columns.
    `validation_hands` defaults to `hands_per_eval`; at 300 hands its noise sd
    is ~0.24, so the pilot should raise it to a few thousand. It costs one match
    per generation, not one per individual, so that is cheap.
    """
    if pop_size < 4:
        # Below 4 the top-half parent pool holds fewer than the 2 distinct
        # parents crossover needs. Fail here rather than inside rng.choice.
        raise ValueError(f"pop_size must be >= 4 for crossover, got {pop_size}")
    rng = np.random.default_rng(seed)
    level = condition.memory_level
    window = condition.window
    validation_hands = hands_per_eval if validation_hands is None else validation_hands
    pop = [TabularBot(level, window, rng=rng) for _ in range(pop_size)]
    opponent = RandomBot() if opponent is None else opponent
    log = []
    for gen in range(generations):
        evaluation_seed = int(
            rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64)
        )
        fitness = np.array([
            play_match(b, opponent, hands_per_eval, np.random.default_rng(evaluation_seed))
            for b in pop
        ])
        order = np.argsort(fitness)[::-1]
        validation = validation_score(pop[order[0]], validation_hands)
        log.append((gen, fitness.max(), fitness.mean(), validation))
        print(f"  gen {gen:2d}  best {fitness.max():+.3f}  "
              f"mean {fitness.mean():+.3f}  validation {validation:+.3f}")
        # elitism: keep top 2; refill via crossover + mutation of top half
        parents = [pop[i] for i in order[: pop_size // 2]]
        next_pop = [pop[order[0]], pop[order[1]]]
        while len(next_pop) < pop_size:
            pa, pb = rng.choice(len(parents), 2, replace=False)
            mask = rng.random(parents[pa].genome.shape) < 0.5
            child = np.where(mask, parents[pa].genome, parents[pb].genome)
            mut = rng.random(child.shape) < mutation_rate
            child = child + mut * rng.normal(0, mutation_sigma, child.shape)
            next_pop.append(
                TabularBot(level, window, genome=child, rng=rng)
            )
        pop = next_pop
    return pop, log
