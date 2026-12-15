"""Post-hoc sensitivity of frozen validation contrasts to match schedules.

The archived B-low and B-high entrants are re-evaluated against RandomBot on a
small, fixed set of validation schedules. Formal results are not replaced or
pooled. The diagnostic asks how much the paired B-high minus B-low contrast
changes when the common-random-numbers schedule changes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import re
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from full_run_launcher import EXPERIMENT_SEEDS, FULL_VALIDATION_HANDS
from leduc_checkpoints import environment_fingerprint
from leduc_core import CONDITIONS, RandomBot, play_match
from leduc_evolution import VALIDATION_SEED
from leduc_tournament import load_evolved_entrants


SCOPE = (
    "POST-HOC READ-ONLY VALIDATION-SCHEDULE SENSITIVITY - "
    "DOES NOT REPLACE FORMAL RESULTS"
)
DEFAULT_DIAGNOSTIC_ID = "validation_schedule_sensitivity"
DEFAULT_SCHEDULE_COUNT = 10
SCHEDULE_SEED_TAG = 0x56414C  # ASCII "VAL"


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validation_schedule_seeds(count: int) -> tuple[int, ...]:
    """Return the formal schedule followed by deterministic new schedules."""
    if count < 2:
        raise ValueError("At least two schedules are required for sensitivity")
    sequence = np.random.SeedSequence([VALIDATION_SEED, SCHEDULE_SEED_TAG])
    generated = sequence.generate_state(count - 1, dtype=np.uint64)
    seeds = (int(VALIDATION_SEED), *(int(value) for value in generated))
    if len(set(seeds)) != count:
        raise RuntimeError("Validation schedule seed collision")
    return seeds


def output_root(run_id: str, diagnostic_id: str) -> pathlib.Path:
    pattern = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
    if not re.fullmatch(pattern, run_id) or run_id in {".", ".."}:
        raise ValueError("run_id must be a single path-safe name")
    if not re.fullmatch(pattern, diagnostic_id) or diagnostic_id in {".", ".."}:
        raise ValueError("diagnostic_id must be a single path-safe name")
    return pathlib.Path("measurements") / "analysis" / run_id / diagnostic_id


def evaluate_entrants(full_root: pathlib.Path, schedule_seeds, hands: int,
                      progress=None) -> list[dict]:
    """Evaluate every archived evolved entrant on every fixed schedule."""
    if hands <= 0:
        raise ValueError("hands must be positive")
    rows = []
    for replication_seed in EXPERIMENT_SEEDS:
        entrants = load_evolved_entrants(full_root, int(replication_seed))
        by_label = {entrant.label: entrant for entrant in entrants}
        for condition in CONDITIONS:
            low = by_label[f"{condition.name}_B-low"]
            high = by_label[f"{condition.name}_B-high"]
            for schedule_index, schedule_seed in enumerate(schedule_seeds):
                low_score = float(play_match(
                    low.bot, RandomBot(), hands,
                    np.random.default_rng(int(schedule_seed)),
                ))
                high_score = float(play_match(
                    high.bot, RandomBot(), hands,
                    np.random.default_rng(int(schedule_seed)),
                ))
                row = {
                    "condition": condition.name,
                    "replication_seed": int(replication_seed),
                    "schedule_index": int(schedule_index),
                    "schedule_seed": int(schedule_seed),
                    "is_formal_schedule": bool(schedule_seed == VALIDATION_SEED),
                    "hands_per_entrant": int(hands),
                    "b_low_score": low_score,
                    "b_high_score": high_score,
                    "paired_difference": high_score - low_score,
                }
                rows.append(row)
                if progress is not None:
                    progress(row)
    return rows


def summarize_rows(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Summarize at schedule x condition, seed, and condition levels."""
    if not rows:
        raise ValueError("No schedule-sensitivity rows supplied")
    grouped_schedule = defaultdict(list)
    grouped_seed = defaultdict(list)
    for row in rows:
        grouped_schedule[(row["condition"], row["schedule_index"])].append(row)
        grouped_seed[(row["condition"], row["replication_seed"])].append(row)

    schedule_rows = []
    for (condition, schedule_index), group in sorted(grouped_schedule.items()):
        differences = np.asarray(
            [row["paired_difference"] for row in group], dtype=np.float64
        )
        schedule_seeds = {row["schedule_seed"] for row in group}
        if len(schedule_seeds) != 1:
            raise RuntimeError("One schedule index mapped to multiple seeds")
        schedule_rows.append({
            "condition": condition,
            "schedule_index": schedule_index,
            "schedule_seed": next(iter(schedule_seeds)),
            "is_formal_schedule": all(row["is_formal_schedule"] for row in group),
            "replication_count": len(group),
            "condition_mean_paired_difference": float(np.mean(differences)),
            "condition_sample_sd_across_replications": (
                float(np.std(differences, ddof=1)) if len(group) > 1 else float("nan")
            ),
        })

    seed_rows = []
    for (condition, replication_seed), group in sorted(grouped_seed.items()):
        group = sorted(group, key=lambda row: row["schedule_index"])
        differences = np.asarray(
            [row["paired_difference"] for row in group], dtype=np.float64
        )
        formal = [row for row in group if row["is_formal_schedule"]]
        if len(formal) != 1:
            raise RuntimeError("Expected exactly one formal validation schedule")
        seed_rows.append({
            "condition": condition,
            "replication_seed": replication_seed,
            "formal_paired_difference": formal[0]["paired_difference"],
            "mean_paired_difference_across_schedules": float(np.mean(differences)),
            "sample_sd_across_schedules": float(np.std(differences, ddof=1)),
            "positive_schedule_count": int(np.count_nonzero(differences > 0)),
            "schedule_count": len(group),
        })

    condition_rows = []
    by_condition = defaultdict(list)
    for row in schedule_rows:
        by_condition[row["condition"]].append(row)
    for condition in [item.name for item in CONDITIONS]:
        group = sorted(by_condition[condition], key=lambda row: row["schedule_index"])
        means = np.asarray(
            [row["condition_mean_paired_difference"] for row in group],
            dtype=np.float64,
        )
        formal = [row for row in group if row["is_formal_schedule"]]
        if len(formal) != 1:
            raise RuntimeError("Expected one formal condition-level schedule result")
        schedule_sd = float(np.std(means, ddof=1))
        formal_effect = float(formal[0]["condition_mean_paired_difference"])
        condition_rows.append({
            "condition": condition,
            "formal_condition_mean_paired_difference": formal_effect,
            "mean_condition_effect_across_schedules": float(np.mean(means)),
            "sample_sd_of_condition_effect_across_schedules": schedule_sd,
            "formal_effect_over_schedule_sd": (
                abs(formal_effect) / schedule_sd if schedule_sd > 0 else float("inf")
            ),
            "min_condition_effect": float(np.min(means)),
            "max_condition_effect": float(np.max(means)),
            "positive_schedule_count": int(np.count_nonzero(means > 0)),
            "schedule_count": len(group),
        })
    return schedule_rows, seed_rows, condition_rows


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(root: pathlib.Path, raw_rows: list[dict],
                  schedule_rows: list[dict], seed_rows: list[dict],
                  condition_rows: list[dict], manifest: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "raw": root / "validation_schedule_scores.csv",
        "schedule": root / "validation_schedule_condition_means.csv",
        "seed": root / "validation_schedule_seed_summary.csv",
        "condition": root / "validation_schedule_condition_summary.csv",
        "report": root / "validation_schedule_sensitivity_report.md",
        "manifest": root / "validation_schedule_sensitivity_manifest.json",
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing validation-sensitivity diagnostic: "
            + ", ".join(existing)
        )
    _write_csv(paths["raw"], raw_rows)
    _write_csv(paths["schedule"], schedule_rows)
    _write_csv(paths["seed"], seed_rows)
    _write_csv(paths["condition"], condition_rows)
    report = [
        "# Validation-Schedule Sensitivity of Paired Budget Contrasts",
        "",
        f"**Scope:** {SCOPE}.",
        "",
        "The archived B-low and B-high entrants were evaluated on the same "
        "schedule within each paired comparison. The schedule was then changed "
        "to quantify residual schedule dependence. The summaries are descriptive "
        "sensitivity diagnostics, not confidence intervals or significance tests.",
        "",
        f"- Schedules: {manifest['config']['schedule_count']}",
        f"- Hands per entrant and schedule: {manifest['config']['hands_per_entrant']:,}",
        f"- Replication seeds: {manifest['config']['experiment_seeds']}",
        f"- Total diagnostic hands: {manifest['new_hand_count']:,}",
        "",
        "## Condition-Level Results",
        "",
        "| condition | formal mean delta | mean over schedules | schedule SD | |formal| / SD | positive schedules |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in condition_rows:
        report.append(
            f"| {row['condition']} | "
            f"{row['formal_condition_mean_paired_difference']:+.4f} | "
            f"{row['mean_condition_effect_across_schedules']:+.4f} | "
            f"{row['sample_sd_of_condition_effect_across_schedules']:.4f} | "
            f"{row['formal_effect_over_schedule_sd']:.2f} | "
            f"{row['positive_schedule_count']}/{row['schedule_count']} |"
        )
    report.extend([
        "",
        "The SD in this table is computed from the condition-level mean paired "
        "difference across the three replications for each schedule. It is "
        "therefore on the same aggregation level as the reported condition mean. "
        "With only ten deliberately fixed schedules, it remains a rough "
        "sensitivity description rather than a population uncertainty estimate.",
    ])
    paths["report"].write_text("\n".join(report) + "\n", encoding="utf-8")
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run(run_id: str, *, schedule_count: int = DEFAULT_SCHEDULE_COUNT,
        hands: int = FULL_VALIDATION_HANDS,
        diagnostic_id: str = DEFAULT_DIAGNOSTIC_ID,
        progress=None) -> dict:
    started = time.perf_counter()
    full_root = pathlib.Path("measurements") / "full" / run_id
    root = output_root(run_id, diagnostic_id)
    output_files = list(root.glob("*")) if root.exists() else []
    if output_files:
        raise FileExistsError(f"Diagnostic output directory is not empty: {root}")
    input_paths = [
        full_root / "entrants.npz",
        full_root / "entrants_manifest.json",
        full_root / "run_manifest.json",
    ]
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing formal inputs: " + ", ".join(missing))
    input_hashes_before = {str(path): file_sha256(path) for path in input_paths}
    schedules = validation_schedule_seeds(schedule_count)
    raw_rows = evaluate_entrants(full_root, schedules, hands, progress=progress)
    schedule_rows, seed_rows, condition_rows = summarize_rows(raw_rows)
    input_hashes_after = {str(path): file_sha256(path) for path in input_paths}
    if input_hashes_after != input_hashes_before:
        raise RuntimeError("A formal input changed during schedule sensitivity")

    source_paths = [
        pathlib.Path(__file__),
        pathlib.Path("leduc_core.py"),
        pathlib.Path("leduc_evolution.py"),
        pathlib.Path("leduc_tournament.py"),
        pathlib.Path("full_run_launcher.py"),
    ]
    manifest = {
        "status": "complete",
        "scope": SCOPE,
        "run_id": run_id,
        "diagnostic_id": diagnostic_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "experiment_seeds": [int(seed) for seed in EXPERIMENT_SEEDS],
            "conditions": [condition.name for condition in CONDITIONS],
            "formal_validation_seed": int(VALIDATION_SEED),
            "schedule_seed_rule": "formal seed plus SeedSequence([90000, 0x56414C])",
            "schedule_seeds": [int(seed) for seed in schedules],
            "schedule_count": len(schedules),
            "hands_per_entrant": int(hands),
            "budgets": ["B-low", "B-high"],
        },
        "environment": environment_fingerprint(),
        "source_hashes": {str(path): file_sha256(path) for path in source_paths},
        "formal_input_hashes_before": input_hashes_before,
        "formal_input_hashes_after": input_hashes_after,
        "new_match_count": len(raw_rows) * 2,
        "new_hand_count": len(raw_rows) * 2 * hands,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_outputs(
        root, raw_rows, schedule_rows, seed_rows, condition_rows, manifest
    )
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--schedule-count", type=int, default=DEFAULT_SCHEDULE_COUNT)
    parser.add_argument("--hands", type=int, default=FULL_VALIDATION_HANDS)
    parser.add_argument("--diagnostic-id", default=DEFAULT_DIAGNOSTIC_ID)
    args = parser.parse_args(argv)

    def progress(row):
        print(
            f"{row['condition']:7s} seed {row['replication_seed']} "
            f"schedule {row['schedule_index'] + 1}/{args.schedule_count}",
            flush=True,
        )

    manifest = run(
        args.run_id,
        schedule_count=args.schedule_count,
        hands=args.hands,
        diagnostic_id=args.diagnostic_id,
        progress=progress,
    )
    print(
        f"Completed {manifest['new_match_count']} read-only matches in "
        f"{manifest['elapsed_seconds']:.1f}s; formal inputs unchanged."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
