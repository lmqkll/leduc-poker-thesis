"""Strict pilot orchestration for the frozen Leduc thesis experiment.

This runner does not choose pilot-calibrated values. The author supplies
candidate B-low budgets plus the shared-opponent fitness allocation; the runner
enforces exact hand accounting, runs one shared trajectory per condition to the
largest candidate B-high, and writes the evidence needed to freeze the values.

Example (illustrative values only, not a recommendation):
    python pilot_runner.py --candidate-b-low 600000 1200000 \
        --shared-opponents 5 --hands-per-opponent 200 --run-id pilot_a
"""

import argparse
import csv
import datetime
import hashlib
import json
import pathlib
import re
import shutil
import zlib

import numpy as np

import leduc_ga_demo as demo


PILOT_SEED = 91_001
PILOT_CONDITIONS = ("M0", "M1", "M2")
PILOT_BUDGET_RATIO = 4
PILOT_WORKERS = 2
PILOT_VALIDATION_HANDS = 2_000
PILOT_POPULATION_SIZE = demo.FORMAL_POPULATION_SIZE
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class VisitRecordingBot:
    """Transparent bot wrapper that records visited (infoset, memory-bin) cells."""

    def __init__(self, bot):
        self.bot = bot
        self.memory_level = bot.memory_level
        self.memory_window = bot.memory_window
        self.n_bins = bot.n_bins
        self.bin_counts = np.zeros(self.n_bins, dtype=np.int64)
        self.cell_counts = np.zeros(
            (demo.NUM_INFOSETS, self.n_bins), dtype=np.int64
        )

    def act(self, state, mem_bin: int, rng) -> int:
        player = state.current_player()
        infoset = demo.INFOSET_INDEX[
            (player, state.information_state_string(player))
        ]
        self.bin_counts[mem_bin] += 1
        self.cell_counts[infoset, mem_bin] += 1
        return self.bot.act(state, mem_bin, rng)


def stable_seed(label: str, base_seed: int = PILOT_SEED) -> int:
    """Derive an order-independent seed that also fits checkpoint int64 fields."""
    sequence = np.random.SeedSequence(
        [base_seed, zlib.crc32(label.encode("utf-8"))]
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def hands_per_generation(shared_opponent_count: int,
                         hands_per_opponent: int,
                         population_size: int = PILOT_POPULATION_SIZE) -> int:
    if population_size <= 0:
        raise ValueError("population_size must be positive")
    if not 1 <= shared_opponent_count <= population_size:
        raise ValueError(
            "shared_opponent_count must be between 1 and population_size"
        )
    if hands_per_opponent <= 0:
        raise ValueError("hands_per_opponent must be positive")
    return population_size * shared_opponent_count * hands_per_opponent


def build_budget_plan(candidate_b_low, shared_opponent_count: int,
                      hands_per_opponent: int,
                      population_size: int = PILOT_POPULATION_SIZE) -> list[dict]:
    """Map requested total-hand budgets to exact generation checkpoints."""
    per_generation = hands_per_generation(
        shared_opponent_count, hands_per_opponent, population_size
    )
    budgets = sorted(set(int(value) for value in candidate_b_low))
    if not budgets or budgets[0] <= 0:
        raise ValueError("candidate B-low budgets must be positive")

    plan = []
    for b_low in budgets:
        b_high = PILOT_BUDGET_RATIO * b_low
        for label, budget in (("B-low", b_low), ("B-high", b_high)):
            if budget % per_generation:
                lower = (budget // per_generation) * per_generation
                upper = lower + per_generation
                raise ValueError(
                    f"{label}={budget:,} is not divisible by the "
                    f"{per_generation:,} training hands consumed per generation. "
                    f"Use an exact multiple such as {lower:,} or {upper:,}; the "
                    "runner never rounds a frozen budget silently."
                )
        plan.append({
            "b_low": b_low,
            "b_high": b_high,
            "b_low_generations": b_low // per_generation,
            "b_high_generations": b_high // per_generation,
        })
    return plan


def pilot_source_sha256() -> str:
    return hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()


def _abbreviate(value) -> str:
    text = json.dumps(value, sort_keys=True) if not isinstance(value, str) else value
    return text if len(text) <= 60 else text[:57] + "..."


def describe_config_difference(stored: dict, current: dict) -> str:
    """Name the fields that differ, so a refused resume is diagnosable.

    Saying only "configuration differs" is useless in practice: the most likely
    cause is `core_source_sha256`, because the source is edited between runs.
    A refusal the author cannot diagnose gets worked around, which defeats it.
    """
    lines = ["Changed fields:"]
    for key in sorted(set(stored) | set(current)):
        was, now = stored.get(key, "<absent>"), current.get(key, "<absent>")
        if was != now:
            lines.append(f"- {key}: stored={_abbreviate(was)} "
                         f"current={_abbreviate(now)}")
    if len(lines) == 1:
        lines.append("- (no field-level difference found; compare ordering/types)")
    return "\n".join(lines)


# Measured on this project's workloads; see measurements/parallel_throughput.md.
# Deliberately a range: throughput varies with condition and machine load.
THROUGHPUT_HANDS_PER_SECOND = (9_000, 13_000)


def estimate_runtime_seconds(training_hands: int, validation_hands: int,
                             profiling_hands: int) -> tuple[float, float]:
    total = training_hands + validation_hands + profiling_hands
    fast, slow = max(THROUGHPUT_HANDS_PER_SECOND), min(THROUGHPUT_HANDS_PER_SECOND)
    return total / fast, total / slow


def _nearest_existing_parent(path: pathlib.Path) -> pathlib.Path:
    candidate = path.expanduser().resolve()
    while not candidate.exists():
        if candidate.parent == candidate:
            raise FileNotFoundError(f"No existing parent for {path}")
        candidate = candidate.parent
    return candidate


def estimate_checkpoint_bytes(generations: int, hof_enabled: bool = True) -> int:
    """Conservative uncompressed estimate across all pilot conditions."""
    total_per_generation = 0
    for name in PILOT_CONDITIONS:
        condition = demo.CONDITION_BY_NAME[name]
        rows = demo.NUM_INFOSETS * demo.MEMORY_BINS[condition.memory_level]
        total_per_generation += PILOT_POPULATION_SIZE * rows * demo.NUM_ACTIONS * 8
        if hof_enabled:
            total_per_generation += (
                demo.HOF_CAPACITY * rows * demo.NUM_ACTIONS * 8
            )
    return generations * total_per_generation


def profile_population_memory(population, shared_opponent_count: int,
                              hands_per_opponent: int, seed: int) -> dict:
    """Profile a trained population under its co-evolving opponent distribution.

    This is a separate diagnostic pass and is excluded from the training budget.
    Every candidate faces the same sampled opponents and match-seed schedule.
    """
    if not population:
        raise ValueError("population must not be empty")
    if not 1 <= shared_opponent_count <= len(population):
        raise ValueError("shared_opponent_count is out of range")
    if hands_per_opponent <= 0:
        raise ValueError("hands_per_opponent must be positive")

    rng = np.random.default_rng(seed)
    opponent_indices = rng.choice(
        len(population), size=shared_opponent_count, replace=False
    )
    opponents = [population[int(index)] for index in opponent_indices]
    match_seeds = rng.integers(
        0, np.iinfo(np.uint64).max,
        size=shared_opponent_count, dtype=np.uint64,
    )

    aggregate_bins = np.zeros(population[0].n_bins, dtype=np.int64)
    candidate_coverages = []
    candidate_infoset_coverages = []
    nonzero_cell_visits = []
    for candidate in population:
        recorder = VisitRecordingBot(candidate)
        for opponent, match_seed in zip(opponents, match_seeds):
            demo.play_match(
                recorder, opponent, hands_per_opponent,
                np.random.default_rng(int(match_seed)),
            )
        aggregate_bins += recorder.bin_counts
        # Two denominators, reported separately on purpose. Genome-row coverage
        # divides by NUM_INFOSETS * n_bins, so it necessarily falls as bins are
        # added; infoset coverage divides by NUM_INFOSETS and is comparable
        # across conditions. Quoting only the first would confound "more bins
        # enlarge the denominator" with "the policy reaches fewer situations".
        candidate_coverages.append(
            float(np.count_nonzero(recorder.cell_counts) /
                  recorder.cell_counts.size)
        )
        candidate_infoset_coverages.append(
            float(np.count_nonzero(recorder.cell_counts.any(axis=1)) /
                  demo.NUM_INFOSETS)
        )
        nonzero_cell_visits.extend(
            int(value) for value in recorder.cell_counts[recorder.cell_counts > 0]
        )

    total_decisions = int(aggregate_bins.sum())
    shares = (aggregate_bins / total_decisions if total_decisions
              else np.zeros_like(aggregate_bins, dtype=float))
    nonzero = np.asarray(nonzero_cell_visits, dtype=float)
    percentiles = {}
    if nonzero.size:
        for percentile in (10, 25, 50, 75, 90):
            percentiles[f"p{percentile}"] = float(
                np.percentile(nonzero, percentile)
            )

    return {
        "opponent_indices": [int(index) for index in opponent_indices],
        "total_decisions": total_decisions,
        "bin_counts": [int(value) for value in aggregate_bins],
        "bin_shares": [float(value) for value in shares],
        "empty_bins": [
            index for index, count in enumerate(aggregate_bins) if count == 0
        ],
        "genome_row_denominator": int(demo.NUM_INFOSETS * population[0].n_bins),
        "mean_candidate_coverage": float(np.mean(candidate_coverages)),
        "median_candidate_coverage": float(np.median(candidate_coverages)),
        "min_candidate_coverage": float(np.min(candidate_coverages)),
        "max_candidate_coverage": float(np.max(candidate_coverages)),
        "infoset_denominator": int(demo.NUM_INFOSETS),
        "mean_candidate_infoset_coverage": float(np.mean(candidate_infoset_coverages)),
        "median_candidate_infoset_coverage": float(
            np.median(candidate_infoset_coverages)),
        "nonzero_cell_visit_percentiles": percentiles,
    }


def _write_json(path: pathlib.Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _manifest_config(candidate_b_low, budget_plan, shared_opponent_count,
                     hands_per_opponent, n_workers, validation_hands,
                     checkpoint_dir, summary_dir, hof_enabled) -> dict:
    max_generations = max(item["b_high_generations"] for item in budget_plan)
    condition_seeds = {
        name: stable_seed(f"training:{name}") for name in PILOT_CONDITIONS
    }
    return {
        "pilot_seed": PILOT_SEED,
        "conditions": list(PILOT_CONDITIONS),
        "condition_seeds": condition_seeds,
        "candidate_b_low": sorted(set(int(v) for v in candidate_b_low)),
        "budget_ratio": PILOT_BUDGET_RATIO,
        "budget_plan": budget_plan,
        "population_size": PILOT_POPULATION_SIZE,
        "shared_opponent_count": shared_opponent_count,
        "hands_per_opponent": hands_per_opponent,
        "hall_of_fame": {
            "enabled": bool(hof_enabled),
            "admission": "generation champion; exact-genome duplicates excluded",
            "usable_from": "g+1",
            "capacity": demo.HOF_CAPACITY if hof_enabled else 0,
            "retention": "deterministic reservoir sampling" if hof_enabled else "none",
            "current_slots": (
                demo.HOF_CURRENT_SLOTS if hof_enabled else shared_opponent_count
            ),
            "archive_slots": demo.HOF_ARCHIVE_SLOTS if hof_enabled else 0,
            "archive_sampling_replacement": False,
            "early_fill": "current population",
            "hands_per_opponent": hands_per_opponent,
        },
        "training_hands_per_generation": hands_per_generation(
            shared_opponent_count, hands_per_opponent
        ),
        "max_generations": max_generations,
        "validation_hands_per_generation": validation_hands,
        "validation_excluded_from_training_budget": True,
        "n_workers": n_workers,
        "checkpoint_dir": str(checkpoint_dir),
        "summary_dir": str(summary_dir),
        "core_source_sha256": demo.source_sha256(),
        "pilot_runner_sha256": pilot_source_sha256(),
        "environment": demo.environment_fingerprint(),
    }


def _latest_checkpoint(checkpoint_dir: pathlib.Path, condition, seed: int):
    run_dir = checkpoint_dir / f"{condition.name}_{seed}"
    candidates = []
    for path in run_dir.glob("gen_*.npz"):
        try:
            generation = int(path.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((generation, path))
    return max(candidates, default=(None, None))


def _load_curve(checkpoint_dir: pathlib.Path, condition, seed: int,
                final_generation: int) -> list[tuple]:
    checkpoint = demo.load_generation_checkpoint(
        demo.checkpoint_path(
            checkpoint_dir, condition, seed, final_generation
        )
    )
    return [tuple(float(value) for value in row)
            for row in checkpoint["fitness_log"]]


def _write_learning_curves(path: pathlib.Path, curves: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "condition", "generation", "training_hands", "best_fitness",
            "mean_fitness", "validation_score",
        ])
        for condition_name, rows in curves.items():
            for row in rows:
                writer.writerow([condition_name, *row])


def _summary_markdown(manifest: dict, curves: dict, profiles: list[dict]) -> str:
    lines = [
        "# Pilot Evidence",
        "",
        "This is calibration evidence. The HOF mechanism is already frozen;",
        "the author must record the selected budget values in",
        "`thesis_spec_final.md` before main runs.",
        "",
        "## Configuration",
        "",
        f"- training hands per generation: "
        f"{manifest['training_hands_per_generation']:,}",
        f"- shared opponents: {manifest['shared_opponent_count']}",
        f"- hands per opponent: {manifest['hands_per_opponent']}",
        f"- hall-of-fame enabled: {manifest['hall_of_fame']['enabled']}",
        f"- HOF split: {manifest['hall_of_fame']['current_slots']} current + "
        f"{manifest['hall_of_fame']['archive_slots']} archive; capacity "
        f"{manifest['hall_of_fame']['capacity']}",
        f"- workers: {manifest['n_workers']}",
        f"- validation hands per generation: "
        f"{manifest['validation_hands_per_generation']:,} (excluded from budget)",
        "",
        "## Candidate Budget Checkpoints",
        "",
        "| B-low | low generations | B-high | high generations |",
        "|---:|---:|---:|---:|",
    ]
    for item in manifest["budget_plan"]:
        lines.append(
            f"| {item['b_low']:,} | {item['b_low_generations']} | "
            f"{item['b_high']:,} | {item['b_high_generations']} |"
        )

    lines += [
        "",
        "## Validation At Candidate Budgets",
        "",
        "Read curve shape from validation only. Training fitness has moving",
        "opponents and rotating seeds and is not a learning curve.",
        "",
        "| condition | training hands | validation score |",
        "|---|---:|---:|",
    ]
    requested_budgets = sorted({
        value for item in manifest["budget_plan"]
        for value in (item["b_low"], item["b_high"])
    })
    per_generation = manifest["training_hands_per_generation"]
    for condition_name, rows in curves.items():
        by_hands = {int(row[1]): row for row in rows}
        for budget in requested_budgets:
            row = by_hands[budget]
            lines.append(f"| {condition_name} | {budget:,} | {row[4]:+.6f} |")

    lines += [
        "",
        "## Training-Distribution Memory Profiles (T4 Only)",
        "",
        "These are separate diagnostic matches against a shared sample from the",
        "trained co-evolving population. They are excluded from training budget.",
        "They do not reuse `measurements/bin_coverage.md`.",
        "",
        "**These are NOT the C6 mechanism measurement.** C6 profiles the final",
        "surviving policies under the *tournament entrant* distribution; the",
        "opponents here are drawn from the condition's own co-evolving",
        "population, which is the right distribution for T4's question (is bin",
        "usage degenerate during training?) and the wrong one for C6's. Do not",
        "quote these numbers as C6 evidence -- that is the same substitution",
        "the bin_coverage.md warning exists to prevent.",
        "",
        "Two coverage denominators are reported. Genome-row coverage divides by",
        "NUM_INFOSETS x n_bins and therefore falls mechanically as bins are added;",
        "infoset coverage divides by NUM_INFOSETS and is comparable across",
        "conditions. Read them together, never the first alone.",
        "",
        "| condition | training hands | genome-row coverage | infoset coverage | empty bins | max bin share |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for item in profiles:
        profile = item["profile"]
        lines.append(
            f"| {item['condition']} | {item['training_hands']:,} | "
            f"{profile['mean_candidate_coverage']:.2%} | "
            f"{profile['mean_candidate_infoset_coverage']:.2%} | "
            f"{profile['empty_bins'] or '-'} | "
            f"{max(profile['bin_shares'], default=0.0):.2%} |"
        )
    lines += [
        "",
        "## Decisions Still Required",
        "",
        "- Freeze one B-low/B-high pair after reading the M0 validation curve.",
        "- Hall-of-fame is frozen and recorded in the manifest; do not retune it.",
        "- Freeze the C6 distance, visit threshold, evaluation distribution and",
        "  aggregation definitions before main runs.",
        "",
    ]
    return "\n".join(lines)


def run_pilot(candidate_b_low, shared_opponent_count: int,
              hands_per_opponent: int, run_id: str, n_workers: int = PILOT_WORKERS,
              validation_hands: int = PILOT_VALIDATION_HANDS,
              checkpoint_base=None, summary_base=None, resume: bool = False,
              hof_enabled: bool = True) -> dict:
    """Run or resume the pilot and return paths plus collected evidence."""
    if not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("run_id may contain only letters, numbers, ., _ and -")
    if n_workers <= 0 or validation_hands <= 0:
        raise ValueError("n_workers and validation_hands must be positive")
    if hof_enabled and (
        shared_opponent_count != demo.HOF_SHARED_OPPONENT_COUNT
        or hands_per_opponent != demo.HOF_HANDS_PER_OPPONENT
    ):
        raise ValueError("Frozen HOF pilot requires exactly 5 opponents x 200 hands")

    budget_plan = build_budget_plan(
        candidate_b_low, shared_opponent_count, hands_per_opponent
    )
    checkpoint_base = pathlib.Path(
        checkpoint_base or (demo.DEFAULT_CHECKPOINT_ROOT / "pilot")
    ).expanduser()
    summary_base = pathlib.Path(
        summary_base or (pathlib.Path(__file__).parent / "measurements" / "pilot")
    ).expanduser()
    checkpoint_dir = checkpoint_base / run_id
    summary_dir = summary_base / run_id
    manifest_path = summary_dir / "pilot_manifest.json"

    config = _manifest_config(
        candidate_b_low, budget_plan, shared_opponent_count,
        hands_per_opponent, n_workers, validation_hands,
        checkpoint_dir, summary_dir, hof_enabled,
    )

    if resume:
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume {run_id!r}: {manifest_path} does not exist"
            )
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing["config"] != config:
            raise ValueError(
                "Resume configuration differs from the stored pilot manifest.\n"
                + describe_config_difference(existing["config"], config)
            )
    else:
        if summary_dir.exists() or checkpoint_dir.exists():
            raise FileExistsError(
                f"Pilot run {run_id!r} already exists; pass --resume with the "
                "identical configuration or choose a new run id"
            )
        summary_dir.mkdir(parents=True)
        checkpoint_dir.mkdir(parents=True)
        manifest = {
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "status": "started",
            "config": config,
        }
        _write_json(manifest_path, manifest)
        _write_json(checkpoint_dir / "pilot_manifest.json", manifest)

    demo.warn_if_cloud_synced(checkpoint_dir)
    estimate = estimate_checkpoint_bytes(config["max_generations"], hof_enabled)
    free = shutil.disk_usage(_nearest_existing_parent(checkpoint_dir)).free
    if estimate > 0.8 * free:
        raise OSError(
            f"Pilot checkpoint estimate {estimate / 1e9:.1f} GB exceeds 80% "
            f"of available disk space {free / 1e9:.1f} GB"
        )

    curves = {}
    profiles = []
    max_generations = config["max_generations"]
    per_generation = config["training_hands_per_generation"]
    profile_budgets = sorted({
        value for item in budget_plan
        for value in (item["b_low"], item["b_high"])
    })

    # A planning estimate, printed as a FLAG. It deliberately does not gate the
    # run: throughput drifts with machine load, and T4's three-day hard stop is
    # enforced by the author reading the clock, not by the runner refusing to
    # start. Its job is to make an over-large candidate budget visible in
    # seconds rather than after hours of training.
    profiled_conditions = sum(1 for name in PILOT_CONDITIONS)
    training_hands_total = len(PILOT_CONDITIONS) * max_generations * per_generation
    validation_hands_total = len(PILOT_CONDITIONS) * max_generations * validation_hands
    profiling_hands_total = (
        profiled_conditions * len(profile_budgets)
        * PILOT_POPULATION_SIZE * shared_opponent_count * hands_per_opponent
    )
    fast, slow = estimate_runtime_seconds(
        training_hands_total, validation_hands_total, profiling_hands_total
    )
    print(
        f"Planning estimate for {run_id!r} (not a guarantee):\n"
        f"  training hands    {training_hands_total:>12,}\n"
        f"  validation hands  {validation_hands_total:>12,}  (excluded from budget)\n"
        f"  profiling hands   {profiling_hands_total:>12,}  (excluded from budget)\n"
        f"  checkpoints       {estimate / 1e9:>11.2f} GB\n"
        f"  active runtime    {fast / 60:>8.0f}-{slow / 60:.0f} minutes\n"
        f"  Note: manifest created_at -> completed_at measures elapsed wall clock,\n"
        f"  which includes any time the machine was idle or suspended.",
        flush=True,
    )

    for condition_name in PILOT_CONDITIONS:
        condition = demo.CONDITION_BY_NAME[condition_name]
        seed = config["condition_seeds"][condition_name]
        latest_generation, latest_path = _latest_checkpoint(
            checkpoint_dir, condition, seed
        )
        if latest_generation is None:
            demo.evolve_coevolution_parallel(
                condition, generations=max_generations,
                shared_opponent_count=shared_opponent_count,
                hands_per_opponent=hands_per_opponent, n_workers=n_workers,
                seed=seed, validation_hands=validation_hands,
                hof_enabled=hof_enabled,
                checkpoint_root=checkpoint_dir,
            )
        elif latest_generation < max_generations - 1:
            demo.resume_coevolution_parallel(
                latest_path, generations=max_generations, n_workers=n_workers,
                checkpoint_root=checkpoint_dir,
            )

        raw_curve = _load_curve(
            checkpoint_dir, condition, seed, max_generations - 1
        )
        curves[condition_name] = [
            (
                int(row[0]),
                (int(row[0]) + 1) * per_generation,
                float(row[1]), float(row[2]), float(row[3]),
            )
            for row in raw_curve
        ]

        # M0 included deliberately: one bin makes its bin histogram trivial,
        # but its coverage is the baseline for reading M1/M2 coverage.
        if True:
            for budget in profile_budgets:
                generation = budget // per_generation - 1
                checkpoint = demo.load_generation_checkpoint(
                    demo.checkpoint_path(
                        checkpoint_dir, condition, seed, generation
                    )
                )
                population = demo.population_from_checkpoint(checkpoint)
                profile_seed = stable_seed(
                    f"profile:{condition_name}:{budget}"
                )
                profiles.append({
                    "condition": condition_name,
                    "training_hands": budget,
                    "generation": generation,
                    "profile_seed": profile_seed,
                    "profile": profile_population_memory(
                        population, shared_opponent_count,
                        hands_per_opponent, profile_seed,
                    ),
                })

    _write_learning_curves(summary_dir / "learning_curves.csv", curves)
    _write_json(summary_dir / "memory_profiles.json", profiles)
    (summary_dir / "pilot_summary.md").write_text(
        _summary_markdown(config, curves, profiles), encoding="utf-8"
    )
    completed = {
        "created_at": json.loads(
            manifest_path.read_text(encoding="utf-8")
        )["created_at"],
        "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "status": "complete",
        "config": config,
        "outputs": {
            "learning_curves": str(summary_dir / "learning_curves.csv"),
            "memory_profiles": str(summary_dir / "memory_profiles.json"),
            "summary": str(summary_dir / "pilot_summary.md"),
        },
    }
    _write_json(manifest_path, completed)
    _write_json(checkpoint_dir / "pilot_manifest.json", completed)
    return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-b-low", nargs="+", type=int, required=True)
    parser.add_argument("--shared-opponents", type=int, required=True)
    parser.add_argument("--hands-per-opponent", type=int, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--workers", type=int, default=PILOT_WORKERS)
    parser.add_argument("--validation-hands", type=int,
                        default=PILOT_VALIDATION_HANDS)
    parser.add_argument("--checkpoint-base")
    parser.add_argument("--summary-base")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.resume and not args.run_id:
        parser.error("--resume requires --run-id")
    run_id = args.run_id or datetime.datetime.now().strftime("pilot_%Y%m%d_%H%M%S")
    run_pilot(
        args.candidate_b_low, args.shared_opponents, args.hands_per_opponent,
        run_id=run_id, n_workers=args.workers,
        validation_hands=args.validation_hands,
        checkpoint_base=args.checkpoint_base, summary_base=args.summary_base,
        resume=args.resume,
    )
    print(f"Pilot complete: {run_id}")


if __name__ == "__main__":
    main()
