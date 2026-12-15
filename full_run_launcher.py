"""Full-grid orchestration for the frozen Leduc thesis experiment.

Formal mode has no command-line knobs for the experimental design. It runs one
trajectory per condition and seed to B-high, preserving B-low as the checkpoint
at generation 68. A separate, visibly labelled smoke mode exercises the same
orchestration with tiny non-evidence runs.
"""

import argparse
import datetime
import hashlib
import json
import pathlib
import re
import shutil

import numpy as np

import leduc_ga_demo as demo


# Canonical replication list required by checks.md C5. Every downstream module
# imports this tuple; no other reported-seed list is allowed.
EXPERIMENT_SEEDS = (101, 202, 303)

BUDGET_LEVELS = (
    ("B-low", 2_040_000, 68),
    ("B-high", 8_160_000, 272),
)
FULL_SHARED_OPPONENTS = demo.HOF_SHARED_OPPONENT_COUNT
FULL_HANDS_PER_OPPONENT = demo.HOF_HANDS_PER_OPPONENT
FULL_VALIDATION_HANDS = 2_000
FULL_WORKERS = 2
THROUGHPUT_HANDS_PER_SECOND = (9_000, 13_000)

_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def launcher_source_sha256() -> str:
    return hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()


def genome_sha256(genome: np.ndarray) -> str:
    array = np.ascontiguousarray(genome, dtype=np.float64)
    return hashlib.sha256(array.tobytes()).hexdigest()


def _write_json(path: pathlib.Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def _abbreviate(value) -> str:
    text = json.dumps(value, sort_keys=True) if not isinstance(value, str) else value
    return text if len(text) <= 60 else text[:57] + "..."


def describe_config_difference(stored: dict, current: dict) -> str:
    lines = ["Changed fields:"]
    for key in sorted(set(stored) | set(current)):
        was, now = stored.get(key, "<absent>"), current.get(key, "<absent>")
        if was != now:
            lines.append(
                f"- {key}: stored={_abbreviate(was)} current={_abbreviate(now)}"
            )
    if len(lines) == 1:
        lines.append("- (no field-level difference found; compare ordering/types)")
    return "\n".join(lines)


def hands_per_generation(shared_opponents: int = FULL_SHARED_OPPONENTS,
                         hands_per_opponent: int = FULL_HANDS_PER_OPPONENT,
                         population_size: int = demo.FORMAL_POPULATION_SIZE) -> int:
    return population_size * shared_opponents * hands_per_opponent


def formal_plan() -> dict:
    per_generation = hands_per_generation()
    levels = [
        {"name": name, "hands": hands, "generations": generations,
         "checkpoint_generation": generations - 1}
        for name, hands, generations in BUDGET_LEVELS
    ]
    for level in levels:
        realized = level["generations"] * per_generation
        if realized != level["hands"]:
            raise RuntimeError(
                f"Frozen {level['name']} budget mismatch: {level['hands']:,} "
                f"hands but {level['generations']} generations realize "
                f"{realized:,}"
            )
    if levels[-1]["hands"] != 4 * levels[0]["hands"]:
        raise RuntimeError("Frozen B-high/B-low ratio is not 4")
    return {
        "budget_levels": levels,
        "hands_per_generation": per_generation,
        "max_generations": levels[-1]["generations"],
    }


def planned_run_cells(conditions=None, seeds=None) -> list[tuple[str, int]]:
    conditions = demo.CONDITIONS if conditions is None else conditions
    seeds = EXPERIMENT_SEEDS if seeds is None else tuple(seeds)
    return [
        (condition.name, int(seed))
        for condition in conditions
        for seed in seeds
    ]


def estimate_checkpoint_bytes(generations: int, conditions=None,
                              seeds=None, hof_enabled: bool = True) -> int:
    """Conservative uncompressed estimate for all requested trajectories."""
    conditions = demo.CONDITIONS if conditions is None else conditions
    seeds = EXPERIMENT_SEEDS if seeds is None else tuple(seeds)
    total_per_generation = 0
    for condition in conditions:
        rows = demo.NUM_INFOSETS * demo.MEMORY_BINS[condition.memory_level]
        genomes = demo.FORMAL_POPULATION_SIZE + (
            demo.HOF_CAPACITY if hof_enabled else 0
        )
        total_per_generation += genomes * rows * demo.NUM_ACTIONS * 8
    return generations * len(seeds) * total_per_generation


def estimate_runtime_seconds(training_hands: int,
                             validation_hands: int) -> tuple[float, float]:
    total = training_hands + validation_hands
    fast = max(THROUGHPUT_HANDS_PER_SECOND)
    slow = min(THROUGHPUT_HANDS_PER_SECOND)
    return total / fast, total / slow


def _nearest_existing_parent(path: pathlib.Path) -> pathlib.Path:
    candidate = path.expanduser().resolve()
    while not candidate.exists():
        if candidate.parent == candidate:
            raise FileNotFoundError(f"No existing parent for {path}")
        candidate = candidate.parent
    return candidate


def _latest_checkpoint(checkpoint_root: pathlib.Path, condition, seed: int):
    run_dir = checkpoint_root / f"{condition.name}_{seed}"
    latest = None
    for path in run_dir.glob("gen_*.npz") if run_dir.is_dir() else ():
        try:
            generation = int(path.stem.removeprefix("gen_"))
        except ValueError:
            continue
        if latest is None or generation > latest[0]:
            latest = (generation, path)
    return (None, None) if latest is None else latest


def _save_entrant_archive(path: pathlib.Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def extract_entrants(checkpoint_root: pathlib.Path,
                     summary_root: pathlib.Path,
                     conditions=None, seeds=None,
                     budget_levels=None) -> dict:
    """Extract each checkpoint's evaluated champion into a small audit archive."""
    conditions = demo.CONDITIONS if conditions is None else conditions
    seeds = EXPERIMENT_SEEDS if seeds is None else tuple(seeds)
    budget_levels = formal_plan()["budget_levels"] if budget_levels is None \
        else budget_levels
    arrays = {}
    entrants = []

    for condition in conditions:
        for seed in seeds:
            for level in budget_levels:
                checkpoint_file = demo.checkpoint_path(
                    checkpoint_root, condition, seed,
                    level["checkpoint_generation"],
                )
                if not checkpoint_file.is_file():
                    raise FileNotFoundError(
                        f"Missing {level['name']} checkpoint: {checkpoint_file}"
                    )
                checkpoint = demo.load_generation_checkpoint(checkpoint_file)
                if checkpoint["condition_name"] != condition.name:
                    raise ValueError(f"Condition mismatch in {checkpoint_file}")
                if checkpoint["run_seed"] != seed:
                    raise ValueError(f"Seed mismatch in {checkpoint_file}")
                if checkpoint["generation"] != level["checkpoint_generation"]:
                    raise ValueError(f"Generation mismatch in {checkpoint_file}")
                fitness = checkpoint["fitness"]
                best_index = int(np.argmax(fitness))
                genome = checkpoint["evaluated_population_genomes"][best_index].copy()
                key = f"{condition.name}__{level['name']}__seed_{seed}"
                arrays[key] = genome
                entrants.append({
                    "key": key,
                    "condition": condition.name,
                    "memory_level": condition.memory_level,
                    "memory_window": condition.window,
                    "budget": level["name"],
                    "training_hands": level["hands"],
                    "generation": level["checkpoint_generation"],
                    "seed": seed,
                    "best_population_index": best_index,
                    "fitness": float(fitness[best_index]),
                    "checkpoint": str(checkpoint_file.resolve()),
                    "genome_shape": list(genome.shape),
                    "genome_sha256": genome_sha256(genome),
                })

    archive_path = summary_root / "entrants.npz"
    _save_entrant_archive(archive_path, arrays)
    with np.load(archive_path, allow_pickle=False) as archive:
        if set(archive.files) != set(arrays):
            raise RuntimeError("Entrant archive keys changed during write")
        for key, expected in arrays.items():
            if not np.array_equal(archive[key], expected):
                raise RuntimeError(f"Entrant archive round trip failed for {key}")

    result = {
        "archive": str(archive_path.resolve()),
        "entrant_count": len(entrants),
        "entrants": entrants,
    }
    _write_json(summary_root / "entrants_manifest.json", result)
    return result


def _run_config(checkpoint_root: pathlib.Path, summary_root: pathlib.Path,
                n_workers: int, smoke: bool) -> dict:
    if n_workers <= 0:
        raise ValueError("n_workers must be positive")
    if smoke:
        levels = (
            {"name": "B-low", "hands": 30, "generations": 1,
             "checkpoint_generation": 0},
            {"name": "B-high", "hands": 60, "generations": 2,
             "checkpoint_generation": 1},
        )
        shared_opponents = 1
        hands_per_opponent = 1
        validation_hands = 2
        hof_enabled = False
        evidence_status = "SMOKE ONLY - NOT THESIS EVIDENCE"
    else:
        levels = tuple(formal_plan()["budget_levels"])
        shared_opponents = FULL_SHARED_OPPONENTS
        hands_per_opponent = FULL_HANDS_PER_OPPONENT
        validation_hands = FULL_VALIDATION_HANDS
        hof_enabled = True
        evidence_status = "FORMAL THESIS RUN"

    return {
        "evidence_status": evidence_status,
        "conditions": [condition.name for condition in demo.CONDITIONS],
        "experiment_seeds": list(EXPERIMENT_SEEDS),
        "budget_levels": list(levels),
        "max_generations": levels[-1]["generations"],
        "population_size": demo.FORMAL_POPULATION_SIZE,
        "shared_opponents": shared_opponents,
        "hands_per_opponent": hands_per_opponent,
        "training_hands_per_generation": hands_per_generation(
            shared_opponents, hands_per_opponent
        ),
        "validation_hands": validation_hands,
        "validation_excluded_from_training_budget": True,
        "n_workers": n_workers,
        "hall_of_fame": {
            "enabled": hof_enabled,
            "capacity": demo.HOF_CAPACITY if hof_enabled else 0,
            "current_slots": demo.HOF_CURRENT_SLOTS if hof_enabled else 0,
            "archive_slots": demo.HOF_ARCHIVE_SLOTS if hof_enabled else 0,
        },
        "checkpoint_root": str(checkpoint_root.resolve()),
        "summary_root": str(summary_root.resolve()),
        "checkpoint_code_sha256": demo.source_sha256(),
        "launcher_source_sha256": launcher_source_sha256(),
        "environment": demo.environment_fingerprint(),
    }


def run_full_grid(run_id: str, n_workers: int = FULL_WORKERS,
                  checkpoint_base=None, summary_base=None,
                  resume: bool = False, smoke: bool = False) -> dict:
    """Run or resume the condition × canonical-seed grid."""
    if not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("run_id may contain only letters, numbers, ., _ and -")

    mode = "smoke" if smoke else "full"
    checkpoint_base = pathlib.Path(
        checkpoint_base or (demo.DEFAULT_CHECKPOINT_ROOT / mode)
    ).expanduser()
    summary_base = pathlib.Path(
        summary_base
        or (pathlib.Path(__file__).parent / "measurements" / mode)
    ).expanduser()
    checkpoint_root = checkpoint_base / run_id
    summary_root = summary_base / run_id
    manifest_path = summary_root / "run_manifest.json"
    config = _run_config(checkpoint_root, summary_root, n_workers, smoke)

    if resume:
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume {run_id!r}: {manifest_path} does not exist"
            )
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing["config"] != config:
            raise ValueError(
                "Resume configuration differs from the stored full-run manifest.\n"
                + describe_config_difference(existing["config"], config)
            )
        created_at = existing["created_at"]
    else:
        if summary_root.exists() or checkpoint_root.exists():
            raise FileExistsError(
                f"Run {run_id!r} already exists; pass --resume with the identical "
                "configuration or choose a new run id"
            )
        summary_root.mkdir(parents=True)
        checkpoint_root.mkdir(parents=True)
        created_at = datetime.datetime.now().isoformat(timespec="seconds")

    manifest = {
        "created_at": created_at,
        "status": "running",
        "config": config,
        "completed_trajectories": [],
    }
    _write_json(manifest_path, manifest)
    _write_json(checkpoint_root / "run_manifest.json", manifest)

    demo.warn_if_cloud_synced(checkpoint_root)
    estimate = estimate_checkpoint_bytes(
        config["max_generations"], hof_enabled=config["hall_of_fame"]["enabled"]
    )
    free = shutil.disk_usage(_nearest_existing_parent(checkpoint_root)).free
    if estimate > 0.8 * free:
        raise OSError(
            f"Checkpoint estimate {estimate / (1024 ** 3):.2f} GiB exceeds "
            f"80% of available space {free / (1024 ** 3):.2f} GiB"
        )

    cells = planned_run_cells()
    training_hands = (
        len(cells) * config["max_generations"]
        * config["training_hands_per_generation"]
    )
    validation_hands = (
        len(cells) * config["max_generations"] * config["validation_hands"]
    )
    fast, slow = estimate_runtime_seconds(training_hands, validation_hands)
    print(
        f"{config['evidence_status']} plan for {run_id!r}:\n"
        f"  trajectories      {len(cells):>12}\n"
        f"  training hands    {training_hands:>12,}\n"
        f"  validation hands  {validation_hands:>12,}  (excluded from budget)\n"
        f"  checkpoints       {estimate / (1024 ** 3):>11.2f} GiB uncompressed\n"
        f"  active runtime    {fast / 3600:>8.2f}-{slow / 3600:.2f} hours",
        flush=True,
    )

    completed = []
    for condition in demo.CONDITIONS:
        for seed in EXPERIMENT_SEEDS:
            latest_generation, latest_path = _latest_checkpoint(
                checkpoint_root, condition, seed
            )
            final_generation = config["max_generations"] - 1
            if latest_generation is None:
                demo.evolve_coevolution_parallel(
                    condition,
                    generations=config["max_generations"],
                    shared_opponent_count=config["shared_opponents"],
                    hands_per_opponent=config["hands_per_opponent"],
                    n_workers=n_workers,
                    seed=seed,
                    validation_hands=config["validation_hands"],
                    hof_enabled=config["hall_of_fame"]["enabled"],
                    checkpoint_root=checkpoint_root,
                )
            elif latest_generation < final_generation:
                demo.resume_coevolution_parallel(
                    latest_path,
                    generations=config["max_generations"],
                    n_workers=n_workers,
                    checkpoint_root=checkpoint_root,
                )
            elif latest_generation > final_generation:
                raise ValueError(
                    f"{condition.name}_{seed} has generation {latest_generation}, "
                    f"beyond frozen target {final_generation}"
                )

            for level in config["budget_levels"]:
                required = demo.checkpoint_path(
                    checkpoint_root, condition, seed,
                    level["checkpoint_generation"],
                )
                if not required.is_file():
                    raise FileNotFoundError(
                        f"Completed trajectory lacks {level['name']}: {required}"
                    )
            completed.append({"condition": condition.name, "seed": seed})
            manifest["completed_trajectories"] = completed.copy()
            _write_json(manifest_path, manifest)
            _write_json(checkpoint_root / "run_manifest.json", manifest)

    entrants = extract_entrants(
        checkpoint_root, summary_root,
        budget_levels=config["budget_levels"],
    )
    manifest.update({
        "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "status": "complete",
        "entrants": entrants,
    })
    _write_json(manifest_path, manifest)
    _write_json(checkpoint_root / "run_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    parser.add_argument("--workers", type=int, default=FULL_WORKERS)
    parser.add_argument("--checkpoint-base")
    parser.add_argument("--summary-base")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--smoke", action="store_true",
        help="run a tiny, isolated, explicitly non-evidence orchestration check",
    )
    args = parser.parse_args()
    if args.resume and not args.run_id:
        parser.error("--resume requires --run-id")
    prefix = "smoke" if args.smoke else "full"
    run_id = args.run_id or datetime.datetime.now().strftime(
        f"{prefix}_%Y%m%d_%H%M%S"
    )
    result = run_full_grid(
        run_id, n_workers=args.workers,
        checkpoint_base=args.checkpoint_base,
        summary_base=args.summary_base,
        resume=args.resume, smoke=args.smoke,
    )
    print(f"{result['config']['evidence_status']} complete: {run_id}")


if __name__ == "__main__":
    main()
