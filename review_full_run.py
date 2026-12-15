"""Generate an auditable learning-curve review from a completed full grid."""

import argparse
import csv
import datetime
import json
import pathlib

import numpy as np

import full_run_launcher as launcher
import leduc_ga_demo as demo


TRAILING_WINDOWS = (10, 20, 30, 40)
LATE_SEGMENTS = ((68, 136), (136, 204), (204, 272))


def linear_slope(values) -> float:
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        raise ValueError("A slope requires at least two values")
    x = np.arange(values.size, dtype=float)
    return float(np.polyfit(x, values, 1)[0])


def mean_sd(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("Cannot summarize an empty sequence")
    sd = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return float(np.mean(values)), sd


def slope_sign_summary(slopes: dict[int, float]) -> str:
    values = np.asarray(list(slopes.values()), dtype=float)
    if np.all(values > 0):
        return "all positive"
    if np.all(values < 0):
        return "all negative"
    if np.all(values == 0):
        return "all zero"
    return "mixed signs"


def _load_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _condition(name: str):
    try:
        return demo.CONDITION_BY_NAME[name]
    except KeyError as exc:
        raise ValueError(f"Unknown condition in formal manifest: {name}") from exc


def collect_review(run_dir: pathlib.Path) -> dict:
    run_dir = pathlib.Path(run_dir).resolve()
    manifest_path = run_dir / "run_manifest.json"
    entrant_manifest_path = run_dir / "entrants_manifest.json"
    entrant_archive_path = run_dir / "entrants.npz"
    for path in (manifest_path, entrant_manifest_path, entrant_archive_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    manifest = _load_json(manifest_path)
    if manifest.get("status") != "complete":
        raise ValueError("Full-run manifest is not complete")
    config = manifest["config"]
    if config.get("evidence_status") != "FORMAL THESIS RUN":
        raise ValueError("Refusing to review a non-formal run as thesis evidence")
    if tuple(config["experiment_seeds"]) != launcher.EXPERIMENT_SEEDS:
        raise ValueError("Formal manifest seed list differs from EXPERIMENT_SEEDS")
    if config["conditions"] != [c.name for c in demo.CONDITIONS]:
        raise ValueError("Formal manifest condition list differs from CONDITIONS")

    levels = {row["name"]: row for row in config["budget_levels"]}
    if set(levels) != {"B-low", "B-high"}:
        raise ValueError("Formal manifest must contain B-low and B-high")
    max_generations = int(config["max_generations"])
    checkpoint_root = pathlib.Path(config["checkpoint_root"])
    expected_cells = launcher.planned_run_cells()
    if len(manifest["completed_trajectories"]) != len(expected_cells):
        raise ValueError("Manifest does not report every planned trajectory complete")

    entrant_manifest = _load_json(entrant_manifest_path)
    entrant_rows = {row["key"]: row for row in entrant_manifest["entrants"]}
    expected_entrant_count = len(expected_cells) * len(levels)
    if entrant_manifest["entrant_count"] != expected_entrant_count:
        raise ValueError("Entrant count differs from condition x seed x budget plan")

    curve_rows = []
    trajectory_rows = []
    duplicate_rows = []
    checkpoint_counts = {}

    with np.load(entrant_archive_path, allow_pickle=False) as entrants:
        if set(entrants.files) != set(entrant_rows):
            raise ValueError("Entrant archive keys differ from entrant manifest")

        for condition_name, seed in expected_cells:
            condition = _condition(condition_name)
            run_checkpoint_dir = checkpoint_root / f"{condition_name}_{seed}"
            checkpoint_files = list(run_checkpoint_dir.glob("gen_*.npz"))
            checkpoint_counts[f"{condition_name}_{seed}"] = len(checkpoint_files)
            if len(checkpoint_files) != max_generations:
                raise ValueError(
                    f"{condition_name}_{seed} has {len(checkpoint_files)} "
                    f"checkpoints, expected {max_generations}"
                )

            final_checkpoint = demo.load_generation_checkpoint(
                demo.checkpoint_path(
                    checkpoint_root, condition, seed, max_generations - 1
                )
            )
            log = np.asarray(final_checkpoint["fitness_log"], dtype=float)
            if log.shape != (max_generations, 4):
                raise ValueError(
                    f"{condition_name}_{seed} fitness log shape is {log.shape}"
                )
            if not np.array_equal(log[:, 0], np.arange(max_generations)):
                raise ValueError(f"{condition_name}_{seed} generation log has gaps")

            for generation, best, mean, validation in log:
                curve_rows.append({
                    "condition": condition_name,
                    "seed": seed,
                    "generation": int(generation),
                    "training_hands": (
                        (int(generation) + 1)
                        * config["training_hands_per_generation"]
                    ),
                    "best_fitness": float(best),
                    "mean_fitness": float(mean),
                    "validation_score": float(validation),
                })

            validation = log[:, 3]
            low_generation = levels["B-low"]["checkpoint_generation"]
            high_generation = levels["B-high"]["checkpoint_generation"]
            slopes = {
                window: linear_slope(validation[-window:])
                for window in TRAILING_WINDOWS
            }
            segments = {
                f"segment_{start}_{end - 1}_mean": float(
                    np.mean(validation[start:end])
                )
                for start, end in LATE_SEGMENTS
            }

            low_key = f"{condition_name}__B-low__seed_{seed}"
            high_key = f"{condition_name}__B-high__seed_{seed}"
            low_genome = entrants[low_key]
            high_genome = entrants[high_key]
            exact_duplicate = bool(np.array_equal(low_genome, high_genome))
            duplicate_rows.append({
                "condition": condition_name,
                "seed": seed,
                "exact_genome_duplicate": exact_duplicate,
                "low_genome_sha256": entrant_rows[low_key]["genome_sha256"],
                "high_genome_sha256": entrant_rows[high_key]["genome_sha256"],
                "behavioural_tv_status": "deferred to tournament C7",
            })

            trajectory_rows.append({
                "condition": condition_name,
                "seed": seed,
                "b_low_validation": float(validation[low_generation]),
                "b_high_validation": float(validation[high_generation]),
                "validation_delta": float(
                    validation[high_generation] - validation[low_generation]
                ),
                **{f"slope_{window}": value
                   for window, value in slopes.items()},
                "slope_signs": slope_sign_summary(slopes),
                **segments,
                "exact_genome_duplicate": exact_duplicate,
            })

    condition_summaries = []
    for condition in demo.CONDITIONS:
        rows = [row for row in trajectory_rows
                if row["condition"] == condition.name]
        low_mean, low_sd = mean_sd([row["b_low_validation"] for row in rows])
        high_mean, high_sd = mean_sd([row["b_high_validation"] for row in rows])
        delta_mean, delta_sd = mean_sd([row["validation_delta"] for row in rows])
        condition_summaries.append({
            "condition": condition.name,
            "b_low_mean": low_mean,
            "b_low_sd": low_sd,
            "b_high_mean": high_mean,
            "b_high_sd": high_sd,
            "paired_delta_mean": delta_mean,
            "paired_delta_sd": delta_sd,
            "exact_duplicate_count": sum(
                row["exact_genome_duplicate"] for row in rows
            ),
            "slope_signs_by_seed": "; ".join(
                f"{row['seed']}={row['slope_signs']}" for row in rows
            ),
        })

    return {
        "run_dir": str(run_dir),
        "manifest": manifest,
        "curve_rows": curve_rows,
        "trajectory_rows": trajectory_rows,
        "duplicate_rows": duplicate_rows,
        "condition_summaries": condition_summaries,
        "checkpoint_counts": checkpoint_counts,
        "corrupt_artifacts": [
            str(path) for path in checkpoint_root.rglob("*.corrupt")
        ],
        "current_checkpoint_code_sha256": demo.source_sha256(),
        "current_launcher_source_sha256": launcher.launcher_source_sha256(),
    }


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: float) -> str:
    return f"{value:+.4f}"


def render_markdown(review: dict) -> str:
    manifest = review["manifest"]
    config = manifest["config"]
    lines = [
        "# Formal Full-Run Training Review",
        "",
        "## Provenance and integrity",
        "",
        f"- Run: `{pathlib.Path(review['run_dir']).name}`.",
        f"- Created: {manifest['created_at']}; completed: {manifest['completed_at']}.",
        f"- Environment: Python {config['environment']['python']}, NumPy "
        f"{config['environment']['numpy']}, OpenSpiel "
        f"{config['environment']['open_spiel']}, "
        f"{config['environment']['platform']}.",
        f"- Trajectories: {len(review['checkpoint_counts'])}; every trajectory has "
        f"{config['max_generations']} checkpoints.",
        f"- Training hands: {len(review['checkpoint_counts']) * config['max_generations'] * config['training_hands_per_generation']:,}.",
        f"- Evolved entrants: {len(review['duplicate_rows']) * 2}; low/high champion archives verified separately by the launcher audit.",
        f"- Checkpoint code hash unchanged since training: "
        f"{config['checkpoint_code_sha256'] == review['current_checkpoint_code_sha256']}.",
        f"- Launcher hash unchanged since training: "
        f"{config['launcher_source_sha256'] == review['current_launcher_source_sha256']}.",
        f"- Preserved interrupted-write artefacts: {len(review['corrupt_artifacts'])}; "
        "excluded from checkpoint discovery and never used for resume or analysis.",
        "",
        "## Validation summary",
        "",
        "Validation uses the fixed RandomBot ruler and 2,000 hands per generation. "
        "Training fitness is retained in the CSV for audit only; it is not a learning curve because opponents and evaluation schedules move each generation.",
        "",
        "| condition | B-low mean ± sd | B-high mean ± sd | paired Δ mean ± sd | exact low/high duplicates | trailing-slope signs |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in review["condition_summaries"]:
        lines.append(
            f"| {row['condition']} | {_fmt(row['b_low_mean'])} ± {row['b_low_sd']:.4f} "
            f"| {_fmt(row['b_high_mean'])} ± {row['b_high_sd']:.4f} "
            f"| {_fmt(row['paired_delta_mean'])} ± {row['paired_delta_sd']:.4f} "
            f"| {row['exact_duplicate_count']}/{len(launcher.EXPERIMENT_SEEDS)} "
            f"| {row['slope_signs_by_seed']} |"
        )

    lines.extend([
        "",
        "## Per-seed diagnostics",
        "",
        "The four slopes are computed over the final 10/20/30/40 validation points. "
        "Their signs are descriptive flags, not a post-hoc convergence threshold.",
        "",
        "| condition | seed | B-low | B-high | Δ | slope10 | slope20 | slope30 | slope40 | late means (68–135 / 136–203 / 204–271) | exact duplicate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for row in review["trajectory_rows"]:
        lines.append(
            f"| {row['condition']} | {row['seed']} | "
            f"{_fmt(row['b_low_validation'])} | {_fmt(row['b_high_validation'])} "
            f"| {_fmt(row['validation_delta'])} | {_fmt(row['slope_10'])} "
            f"| {_fmt(row['slope_20'])} | {_fmt(row['slope_30'])} "
            f"| {_fmt(row['slope_40'])} | "
            f"{_fmt(row['segment_68_135_mean'])} / "
            f"{_fmt(row['segment_136_203_mean'])} / "
            f"{_fmt(row['segment_204_271_mean'])} | "
            f"{row['exact_genome_duplicate']} |"
        )

    lines.extend([
        "",
        "## Interpretation boundaries",
        "",
        "- This document reviews training health. It contains no tournament payoff, CFR, replicator or survival result.",
        "- A positive or negative validation delta is versus the fixed RandomBot diagnostic, not evidence about ecological survival.",
        "- Recent slopes and late-segment means must be reported beside later survival results; they do not prove full convergence.",
        "- Exact genome equality is the first C7 gate only. Non-identical genomes are not necessarily behaviourally different because softmax-invariant shifts and unvisited genes can differ. Behavioural TV remains deferred to the tournament distribution.",
        "- The preserved `.corrupt` file records the interrupted Windows Update write. The preceding checkpoint was A2-replayed exactly before resume; the completed run contains the full expected checkpoint grid.",
        "",
        f"Generated {datetime.datetime.now().isoformat(timespec='seconds')} by `review_full_run.py`.",
        "",
    ])
    return "\n".join(lines)


def write_review(run_dir: pathlib.Path) -> dict:
    run_dir = pathlib.Path(run_dir).resolve()
    review = collect_review(run_dir)
    _write_csv(run_dir / "learning_curves.csv", review["curve_rows"])
    _write_csv(run_dir / "trajectory_diagnostics.csv", review["trajectory_rows"])
    _write_csv(run_dir / "exact_duplicate_check.csv", review["duplicate_rows"])
    (run_dir / "training_review.md").write_text(
        render_markdown(review), encoding="utf-8"
    )
    return review


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    review = write_review(pathlib.Path(args.run_dir))
    print(
        f"Reviewed {len(review['checkpoint_counts'])} trajectories and "
        f"{len(review['curve_rows'])} generation rows."
    )


if __name__ == "__main__":
    main()
