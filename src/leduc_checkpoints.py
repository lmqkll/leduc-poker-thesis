"""Audit checkpoints: writing, reading, and provenance stamping.

Split out of `leduc_ga_demo.py` on 2026-08-08. Storage only -- it deliberately
does not import the evaluator, which is why `re_evaluate_checkpoint` lives in
`leduc_evolution` instead: it re-*evaluates*, so it belongs with the evaluator
and keeping it here would make leduc_checkpoints <-> leduc_evolution circular.
"""

import hashlib
import json
import os
import platform
import warnings
from pathlib import Path

import numpy as np
import pyspiel

from leduc_core import (
    CONDITION_BY_NAME,
    MEMORY_BINS,
    NUM_ACTIONS,
    NUM_INFOSETS,
    MemoryCondition,
    TabularBot,
)

CHECKPOINT_SCHEMA_VERSION = 4
READABLE_CHECKPOINT_SCHEMAS = (3, CHECKPOINT_SCHEMA_VERSION)


def environment_fingerprint() -> dict:
    """Interpreter and library versions, stamped into every checkpoint.

    The source hash catches edits to this file; it says nothing about the stack
    underneath. A multi-day run that spans an interpreter or library upgrade is
    a real, if small, reproducibility gap. Recorded always; on resume a mismatch
    is a FLAG (warning), not an ASSERT — cross-environment agreement has been
    measured for this pipeline (see checks.md C1), so a mismatch is a reason to
    look, not a reason to stop.
    """
    try:
        openspiel_version = pyspiel.__version__
    except AttributeError:
        openspiel_version = "unknown"
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "numpy": np.__version__,
        "open_spiel": openspiel_version,
    }



def source_sha256() -> str:
    """SHA-256 over ALL project modules, stamped into every checkpoint.

    A full run spans days. Without this, a mid-run edit to the GA is invisible
    afterwards: the checkpoints look uniform and nothing records that generation
    40 was produced by different code than generation 4. There is no git
    repository yet, so this is the only provenance the runs carry.

    Hashing every module, not just this file, is required after the 2026-08-08
    split: the GA now lives in `leduc_evolution` and the game in `leduc_core`,
    so a hash of this file alone would miss exactly the edits that matter.
    Modules are hashed in sorted name order so the digest is order-independent.
    """
    digest = hashlib.sha256()
    here = Path(__file__).parent
    for name in sorted(("leduc_core.py", "leduc_checkpoints.py",
                        "leduc_evolution.py")):
        try:
            digest.update(name.encode("utf-8"))
            digest.update((here / name).read_bytes())
        except OSError:
            return "unavailable"
    return digest.hexdigest()

# environment variable. Only final figures and summary tables belong in OneDrive.
DEFAULT_CHECKPOINT_ROOT = Path(
    os.environ.get("THESIS_RUNS_DIR") or (Path.home() / "thesis_runs")
)

# Substrings that indicate a cloud-sync root. Heuristic on purpose: this warns,
# it does not block, because the author may deliberately choose such a path.
_CLOUD_SYNC_MARKERS = ("onedrive", "dropbox", "google drive", "icloud", "box sync")


def warn_if_cloud_synced(path) -> bool:
    """FLAG (not ASSERT): warn when checkpoints would land in a synced folder."""
    lowered = str(Path(path).expanduser().resolve()).lower()
    hit = next((m for m in _CLOUD_SYNC_MARKERS if m in lowered), None)
    if hit:
        warnings.warn(
            f"Checkpoint root {path!r} looks cloud-synced (matched {hit!r}). "
            "Several GB of .npz will be written here and may be turned into "
            "cloud-only placeholders that later runs cannot read. Set "
            "THESIS_RUNS_DIR to a local path.",
            RuntimeWarning, stacklevel=2,
        )
    return hit is not None


def checkpoint_path(checkpoint_root, condition: MemoryCondition,
                    run_seed: int, generation: int) -> Path:
    """Return the spec path for one evaluated generation's audit snapshot."""
    return (Path(checkpoint_root).expanduser() / f"{condition.name}_{run_seed}" /
            f"gen_{generation}.npz")


def save_generation_checkpoint(
        checkpoint_root, condition: MemoryCondition, run_seed: int,
        generation: int, population, fitness: np.ndarray, fitness_log,
        evaluation_seed: int, shared_opponent_indices: np.ndarray,
        hands_per_opponent: int, elitism: int, tournament_k: int,
        mutation_rate: float, mutation_sigma: float,
        validation_hands: int, rng_state: dict | None = None,
        *, hof_enabled: bool = False, shared_opponent_count: int | None = None,
        current_opponent_indices: np.ndarray | None = None,
        hof_opponent_indices: np.ndarray | None = None,
        hof_archive_genomes: np.ndarray | None = None,
        hof_archive_admission_generations: np.ndarray | None = None,
        hof_seen_fingerprints: list[str] | None = None,
        hof_distinct_champion_count: int = 0,
        hof_rng_state: dict | None = None,
        hof_capacity: int = 0, hof_current_slots: int = 0,
        hof_archive_slots: int = 0) -> Path:
    """Save the population exactly as it was when this generation was scored.

    The population is deliberately saved before reproduction. That makes the
    stored opponent indices and evaluation seed sufficient to reproduce the
    stored fitness vector exactly (check A2), rather than merely reconstructing
    the next generation's unscored children.

    ``rng_state`` is the generator state captured *before* this generation drew
    anything — its opponent set, its evaluation seed, and its reproduction all
    still lie ahead in that stream. Restoring it and re-running from this
    generation therefore reproduces the remainder of the run bit-for-bit. The
    cost is that resuming repeats one generation of evaluation; the benefit is
    that resume needs no state that the audit snapshot did not already have to
    be correct about.
    """
    if len(population) != len(fitness):
        raise ValueError("Population and fitness vector must have the same length")
    current_opponent_indices = (
        np.asarray(shared_opponent_indices, dtype=np.int64)
        if current_opponent_indices is None
        else np.asarray(current_opponent_indices, dtype=np.int64)
    )
    hof_opponent_indices = np.asarray(
        [] if hof_opponent_indices is None else hof_opponent_indices,
        dtype=np.int64,
    )
    expected_genome_shape = population[0].genome.shape
    if hof_archive_genomes is None:
        hof_archive_genomes = np.empty((0, *expected_genome_shape), dtype=float)
    else:
        hof_archive_genomes = np.asarray(hof_archive_genomes, dtype=float)
    hof_archive_admission_generations = np.asarray(
        [] if hof_archive_admission_generations is None
        else hof_archive_admission_generations,
        dtype=np.int64,
    )
    if len(hof_archive_genomes) != len(hof_archive_admission_generations):
        raise ValueError("HOF archive genomes and admission generations differ in length")
    if hof_archive_genomes.shape[1:] != expected_genome_shape:
        raise ValueError("HOF archive genomes do not match the population genome shape")
    if np.any(hof_opponent_indices < 0) or np.any(
            hof_opponent_indices >= len(hof_archive_genomes)):
        raise ValueError("HOF opponent indices are out of range")
    if shared_opponent_count is None:
        shared_opponent_count = len(current_opponent_indices) + len(hof_opponent_indices)
    if shared_opponent_count != len(current_opponent_indices) + len(hof_opponent_indices):
        raise ValueError("Stored current and HOF opponents do not match shared count")
    path = checkpoint_path(checkpoint_root, condition, run_seed, generation)
    path.parent.mkdir(parents=True, exist_ok=True)
    genomes = np.stack([bot.genome for bot in population])
    np.savez_compressed(
        path,
        schema_version=np.array(CHECKPOINT_SCHEMA_VERSION, dtype=np.int64),
        generation=np.array(generation, dtype=np.int64),
        condition_name=np.array(condition.name),
        # Stored, not derived. If CONDITIONS is ever edited, a checkpoint that
        # only carried a name would be silently rebuilt with the NEW window --
        # the same failure class as M1-long defaulting back to M1, one level up.
        # Loading asserts these against CONDITION_BY_NAME, so an edit is loud.
        memory_level=np.array(condition.memory_level, dtype=np.int64),
        memory_window=np.array(condition.window, dtype=np.int64),
        run_seed=np.array(run_seed, dtype=np.int64),
        evaluated_population_genomes=genomes,
        fitness=np.asarray(fitness, dtype=float),
        fitness_log=np.asarray(fitness_log, dtype=float),
        evaluation_seed=np.array(evaluation_seed, dtype=np.uint64),
        shared_opponent_count=np.array(shared_opponent_count, dtype=np.int64),
        shared_opponent_indices=np.asarray(shared_opponent_indices, dtype=np.int64),
        current_opponent_indices=current_opponent_indices,
        hof_opponent_indices=hof_opponent_indices,
        hands_per_opponent=np.array(hands_per_opponent, dtype=np.int64),
        population_size=np.array(len(population), dtype=np.int64),
        elitism=np.array(elitism, dtype=np.int64),
        tournament_k=np.array(tournament_k, dtype=np.int64),
        mutation_rate=np.array(mutation_rate, dtype=float),
        mutation_sigma=np.array(mutation_sigma, dtype=float),
        validation_hands=np.array(validation_hands, dtype=np.int64),
        # json, not pickle: checkpoints are loaded with allow_pickle=False.
        rng_state_json=np.array(json.dumps(rng_state) if rng_state else ""),
        hof_enabled=np.array(bool(hof_enabled)),
        hof_capacity=np.array(hof_capacity, dtype=np.int64),
        hof_current_slots=np.array(hof_current_slots, dtype=np.int64),
        hof_archive_slots=np.array(hof_archive_slots, dtype=np.int64),
        hof_archive_genomes=hof_archive_genomes,
        hof_archive_admission_generations=hof_archive_admission_generations,
        hof_seen_fingerprints=np.asarray(
            [] if hof_seen_fingerprints is None else hof_seen_fingerprints,
            dtype="<U64",
        ),
        hof_distinct_champion_count=np.array(
            hof_distinct_champion_count, dtype=np.int64
        ),
        hof_rng_state_json=np.array(
            json.dumps(hof_rng_state) if hof_rng_state else ""
        ),
        code_sha256=np.array(source_sha256()),
        environment_json=np.array(json.dumps(environment_fingerprint())),
    )
    return path


def load_generation_checkpoint(path) -> dict:
    """Load one audit checkpoint without allowing pickle-based payloads."""
    base_required = {
        "schema_version", "generation", "condition_name", "run_seed",
        "memory_level", "memory_window",
        "evaluated_population_genomes", "fitness", "fitness_log",
        "evaluation_seed", "shared_opponent_indices", "hands_per_opponent",
        "population_size", "elitism", "tournament_k", "mutation_rate",
        "mutation_sigma", "validation_hands", "rng_state_json", "code_sha256",
        "environment_json",
    }
    hof_required = {
        "shared_opponent_count", "current_opponent_indices",
        "hof_opponent_indices", "hof_enabled", "hof_capacity",
        "hof_current_slots", "hof_archive_slots", "hof_archive_genomes",
        "hof_archive_admission_generations", "hof_seen_fingerprints",
        "hof_distinct_champion_count", "hof_rng_state_json",
    }
    with np.load(Path(path), allow_pickle=False) as archive:
        schema_version = int(archive["schema_version"].item())
        if schema_version not in READABLE_CHECKPOINT_SCHEMAS:
            raise ValueError(
                f"Unsupported checkpoint schema {schema_version}; readable "
                f"schemas are {READABLE_CHECKPOINT_SCHEMAS}"
            )
        required = base_required | (hof_required if schema_version >= 4 else set())
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Checkpoint is missing fields: {sorted(missing)}")
        checkpoint = {name: archive[name].copy() for name in required}

    if schema_version == 3:
        genome_shape = checkpoint["evaluated_population_genomes"].shape[1:]
        checkpoint.update({
            "shared_opponent_count": np.array(
                len(checkpoint["shared_opponent_indices"]), dtype=np.int64
            ),
            "current_opponent_indices": checkpoint["shared_opponent_indices"].copy(),
            "hof_opponent_indices": np.empty(0, dtype=np.int64),
            "hof_enabled": np.array(False),
            "hof_capacity": np.array(0, dtype=np.int64),
            "hof_current_slots": np.array(0, dtype=np.int64),
            "hof_archive_slots": np.array(0, dtype=np.int64),
            "hof_archive_genomes": np.empty((0, *genome_shape), dtype=float),
            "hof_archive_admission_generations": np.empty(0, dtype=np.int64),
            "hof_seen_fingerprints": np.empty(0, dtype="<U64"),
            "hof_distinct_champion_count": np.array(0, dtype=np.int64),
            "hof_rng_state_json": np.array(""),
        })

    checkpoint["schema_version"] = schema_version
    checkpoint["generation"] = int(checkpoint["generation"].item())
    checkpoint["condition_name"] = str(checkpoint["condition_name"].item())
    checkpoint["run_seed"] = int(checkpoint["run_seed"].item())
    checkpoint["memory_level"] = int(checkpoint["memory_level"].item())
    checkpoint["memory_window"] = int(checkpoint["memory_window"].item())
    checkpoint["evaluation_seed"] = int(checkpoint["evaluation_seed"].item())
    checkpoint["shared_opponent_count"] = int(
        checkpoint["shared_opponent_count"].item()
    )
    checkpoint["hands_per_opponent"] = int(checkpoint["hands_per_opponent"].item())
    checkpoint["population_size"] = int(checkpoint["population_size"].item())
    checkpoint["elitism"] = int(checkpoint["elitism"].item())
    checkpoint["tournament_k"] = int(checkpoint["tournament_k"].item())
    checkpoint["mutation_rate"] = float(checkpoint["mutation_rate"].item())
    checkpoint["mutation_sigma"] = float(checkpoint["mutation_sigma"].item())
    checkpoint["validation_hands"] = int(checkpoint["validation_hands"].item())
    checkpoint["hof_enabled"] = bool(checkpoint["hof_enabled"].item())
    checkpoint["hof_capacity"] = int(checkpoint["hof_capacity"].item())
    checkpoint["hof_current_slots"] = int(checkpoint["hof_current_slots"].item())
    checkpoint["hof_archive_slots"] = int(checkpoint["hof_archive_slots"].item())
    checkpoint["hof_distinct_champion_count"] = int(
        checkpoint["hof_distinct_champion_count"].item()
    )
    checkpoint["hof_seen_fingerprints"] = [
        str(value) for value in checkpoint["hof_seen_fingerprints"]
    ]
    checkpoint["code_sha256"] = str(checkpoint["code_sha256"].item())
    checkpoint["environment"] = json.loads(str(checkpoint["environment_json"].item()))
    rng_state_json = str(checkpoint["rng_state_json"].item())
    checkpoint["rng_state"] = json.loads(rng_state_json) if rng_state_json else None
    hof_rng_state_json = str(checkpoint["hof_rng_state_json"].item())
    checkpoint["hof_rng_state"] = (
        json.loads(hof_rng_state_json) if hof_rng_state_json else None
    )
    return checkpoint


def population_from_checkpoint(checkpoint: dict):
    """Rebuild the evaluated population using the saved condition name."""
    try:
        condition = CONDITION_BY_NAME[checkpoint["condition_name"]]
    except KeyError as exc:
        raise ValueError(
            f"Unknown checkpoint condition: {checkpoint['condition_name']}"
        ) from exc

    # The checkpoint carries the parameters it was produced with. Rebuilding
    # from the current CONDITIONS table is only safe if the table still agrees;
    # otherwise every genome here was trained under different settings and the
    # rebuilt bots would be a silent lie. Refuse rather than reinterpret.
    stored_level = checkpoint["memory_level"]
    stored_window = checkpoint["memory_window"]
    if (stored_level, stored_window) != (condition.memory_level, condition.window):
        raise ValueError(
            f"Checkpoint for {condition.name!r} was produced with "
            f"memory_level={stored_level}, window={stored_window}, but "
            f"CONDITIONS now says memory_level={condition.memory_level}, "
            f"window={condition.window}. The condition table changed after this "
            "checkpoint was written; these genomes cannot be reinterpreted."
        )

    genomes = checkpoint["evaluated_population_genomes"]
    expected_shape = (NUM_INFOSETS * MEMORY_BINS[stored_level], NUM_ACTIONS)
    if genomes.ndim != 3 or genomes.shape[1:] != expected_shape:
        raise ValueError(
            f"Checkpoint genomes must have shape (population, {expected_shape}); "
            f"found {genomes.shape}"
        )
    if genomes.shape[0] != checkpoint["population_size"]:
        raise ValueError("Checkpoint population_size does not match genome count")
    return [
        TabularBot(stored_level, stored_window, genome=genome.copy())
        for genome in genomes
    ]
