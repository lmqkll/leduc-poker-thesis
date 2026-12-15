"""Public entry point and demo runner for the Leduc GA thesis pipeline.

The implementation was split into `leduc_core`, `leduc_checkpoints` and
`leduc_evolution` on 2026-08-08. This module is kept as the single public
surface because spec section A fixes it as the interface other code must match,
and because `measure_coverage.py` and the standing tests import from it.

Nothing is defined here except the script entry point; everything else is
re-exported. Note for tests: patching a name on THIS module does not affect
the modules that use it, because `from x import y` copies the entry into a
second namespace. Patch the module whose code looks the name up -- the
caller's module -- which is not always the module that defines it.

Run:  python3 leduc_ga_demo.py
"""

import time

import numpy as np

from leduc_core import (
    CONDITION_BY_NAME,
    CONDITIONS,
    GAME,
    INFOSET_INDEX,
    LEDUC_MAX_CHANCE_EVENTS_PER_HAND,
    MEMORY_BINS,
    NUM_ACTIONS,
    NUM_INFOSETS,
    SHARED_INFOSET_INDEX,
    SHARED_NUM_INFOSETS,
    EXPECTED_NUM_INFOSETS,
    MemoryCondition,
    OpponentMemory,
    RandomBot,
    TabularBot,
    _sample_chance_action,
    check_bot_protocol,
    enumerate_infosets,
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
from leduc_evolution import (
    FORMAL_ELITISM,
    FORMAL_MUTATION_RATE,
    FORMAL_MUTATION_SIGMA,
    FORMAL_POPULATION_SIZE,
    FORMAL_TOURNAMENT_K,
    HOF_ARCHIVE_SLOTS,
    HOF_CAPACITY,
    HOF_CURRENT_SLOTS,
    HOF_HANDS_PER_OPPONENT,
    HOF_SHARED_OPPONENT_COUNT,
    VALIDATION_SEED,
    evaluate_population_parallel,
    evaluate_population_serial,
    evolve,
    evolve_coevolution_parallel,
    evolve_coevolution_serial,
    mutate_genome,
    re_evaluate_checkpoint,
    resume_coevolution_parallel,
    resume_coevolution_serial,
    tournament_select,
    uniform_crossover,
    validation_score,
)

__all__ = [
    "GAME", "NUM_ACTIONS", "NUM_INFOSETS", "INFOSET_INDEX", "MEMORY_BINS",
    "CONDITIONS", "CONDITION_BY_NAME", "MemoryCondition", "OpponentMemory",
    "TabularBot", "RandomBot", "play_match", "check_bot_protocol",
    "save_generation_checkpoint", "load_generation_checkpoint",
    "population_from_checkpoint", "checkpoint_path", "source_sha256",
    "environment_fingerprint", "warn_if_cloud_synced",
    "DEFAULT_CHECKPOINT_ROOT", "CHECKPOINT_SCHEMA_VERSION",
    "validation_score", "VALIDATION_SEED", "evaluate_population_serial",
    "evaluate_population_parallel", "re_evaluate_checkpoint",
    "evolve_coevolution_serial", "evolve_coevolution_parallel",
    "resume_coevolution_serial", "resume_coevolution_parallel", "evolve",
    "HOF_CAPACITY", "HOF_CURRENT_SLOTS", "HOF_ARCHIVE_SLOTS",
    "HOF_SHARED_OPPONENT_COUNT", "HOF_HANDS_PER_OPPONENT",
]


if __name__ == "__main__":
    print(
        f"Leduc loaded: {NUM_INFOSETS} player-labeled infosets "
        f"({SHARED_NUM_INFOSETS} string-keyed), {NUM_ACTIONS} actions"
    )

    print("\n[1] Baseline: random vs random, 2000 hands")
    rng = np.random.default_rng(42)
    t0 = time.time()
    avg = play_match(RandomBot(), RandomBot(), 2000, rng)
    dt = time.time() - t0
    print(f"    avg payoff {avg:+.3f}, {2000/dt:.0f} hands/sec with full memory bookkeeping")

    print("\n[2] Memory wrapper check: M2 uses a 50-hand window")
    m2_condition = CONDITION_BY_NAME["M2"]
    m = OpponentMemory(memory_level=2, window=m2_condition.window)
    for r, f in [(1,0),(1,0),(0,1),(1,0),(0,0)]:
        m.record_hand(bool(r), bool(f))
    print(f"    after 5 hands, current bin = {m.current_bin()} (of {m.n_bins}), window = {m.window}")

    print("\n[3] Minimal GA, condition M0, fitness = payoff vs random.")
    print("    Read the validation column, not the fitness columns: selection")
    print("    seeds rotate every generation, so best/mean are not comparable")
    print("    across generations.")
    t0 = time.time()
    evolve(CONDITION_BY_NAME["M0"], seed=42, validation_hands=2000)
    print(f"    GA demo finished in {time.time()-t0:.1f}s")
