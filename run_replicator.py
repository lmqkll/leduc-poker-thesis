"""Run the frozen per-seed replicator analysis on formal tournament matrices."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import pathlib
import sys
import zlib

import numpy as np

from full_run_launcher import EXPERIMENT_SEEDS, formal_plan
from leduc_core import CONDITIONS
from leduc_replicator import (
    EXTINCTION_THRESHOLD,
    ROBUSTNESS_INITIALIZATIONS,
    random_initial_shares,
    run_replicator,
    uniform_initial_shares,
)


FORMAL_STEPS = 10_000
FORMAL_EPSILON = 1e-6
SHIFT_SENSITIVITY_MULTIPLIER = 10.0
SMOKE_STEPS = 25
RANDOM_INITIALIZATION_TAG = "replicator_random_initializations_v1"


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat()


def _write_json(path: pathlib.Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _source_hash(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def robustness_seed(experiment_seed: int) -> int:
    checksum = zlib.crc32(RANDOM_INITIALIZATION_TAG.encode("ascii"))
    sequence = np.random.SeedSequence([int(experiment_seed), int(checksum)])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def replicator_config(run_id: str, smoke: bool = False) -> dict:
    return {
        "run_id": run_id,
        "evidence_status": "SMOKE ONLY - NOT THESIS EVIDENCE" if smoke else "FORMAL",
        "experiment_seeds": list(EXPERIMENT_SEEDS),
        "steps": SMOKE_STEPS if smoke else FORMAL_STEPS,
        "epsilon": FORMAL_EPSILON,
        "extinction_threshold": EXTINCTION_THRESHOLD,
        "primary_initialization": "uniform",
        "random_initializations_per_seed": ROBUSTNESS_INITIALIZATIONS,
        "random_initialization_tag": RANDOM_INITIALIZATION_TAG,
        "time_average_includes_t0": True,
        "shift_rule": "-min(A) + epsilon",
        "shift_sensitivity_multiplier": SHIFT_SENSITIVITY_MULTIPLIER,
        "sensitivity_scope": "uniform initialization only; robustness, not primary",
    }


def expected_labels() -> list[str]:
    budget_names = [level["name"] for level in formal_plan()["budget_levels"]]
    return [
        f"{condition.name}_{budget}"
        for condition in CONDITIONS for budget in budget_names
    ] + ["RandomBot", "CFR"]


def _result_rows(seed: int, labels, result, initialization: str,
                 initialization_index: int | None, analysis: str) -> list[dict]:
    rows = []
    for index, label in enumerate(labels):
        rows.append({
            "seed": int(seed),
            "analysis": analysis,
            "initialization": initialization,
            "initialization_index": initialization_index,
            "entrant": label,
            "time_averaged_share": float(result.time_averaged_share[index]),
            "final_share": float(result.final_share[index]),
            "time_to_extinction": result.time_to_extinction[index],
            "shift_constant": float(result.shift_constant),
        })
    return rows


def _assert_trajectory(trajectory: np.ndarray) -> None:
    if not np.isfinite(trajectory).all() or np.any(trajectory < 0):
        raise RuntimeError("Replicator trajectory contains invalid shares")
    if not np.allclose(trajectory.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise RuntimeError("Replicator shares do not sum to one at every timestep")


def run_seed(matrix: np.ndarray, labels: list[str], seed: int, config: dict) -> dict:
    strategy_count = len(labels)
    uniform = uniform_initial_shares(strategy_count)
    random_seed = robustness_seed(seed)
    random_starts = random_initial_shares(
        strategy_count, config["random_initializations_per_seed"], random_seed
    )

    primary = run_replicator(
        matrix,
        uniform,
        steps=config["steps"],
        epsilon=config["epsilon"],
        extinction_threshold=config["extinction_threshold"],
    )
    _assert_trajectory(primary.trajectory)
    rows = _result_rows(seed, labels, primary, "uniform", None, "primary")

    random_results = []
    for index, initial in enumerate(random_starts):
        result = run_replicator(
            matrix,
            initial,
            steps=config["steps"],
            epsilon=config["epsilon"],
            extinction_threshold=config["extinction_threshold"],
        )
        _assert_trajectory(result.trajectory)
        random_results.append(result)
        rows.extend(_result_rows(
            seed, labels, result, "random", index, "initialization_robustness"
        ))

    sensitivity = run_replicator(
        matrix,
        uniform,
        steps=config["steps"],
        epsilon=config["epsilon"],
        extinction_threshold=config["extinction_threshold"],
        shift_multiplier=config["shift_sensitivity_multiplier"],
    )
    _assert_trajectory(sensitivity.trajectory)
    rows.extend(_result_rows(
        seed, labels, sensitivity, "uniform", None, "shift_sensitivity_10x"
    ))

    return {
        "seed": int(seed),
        "labels": labels,
        "random_seed": random_seed,
        "random_initial_shares": random_starts,
        "primary": primary,
        "random_results": random_results,
        "sensitivity": sensitivity,
        "rows": rows,
    }


def _write_rows(path: pathlib.Path, rows: list[dict]) -> None:
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_seed_result(seed_result: dict, output_dir: pathlib.Path, config: dict) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    primary = seed_result["primary"]
    sensitivity = seed_result["sensitivity"]
    random_trajectories = np.stack([
        result.trajectory for result in seed_result["random_results"]
    ])
    np.savez_compressed(
        output_dir / "replicator_trajectories.npz",
        labels=np.asarray(seed_result["labels"], dtype=np.str_),
        primary_uniform=primary.trajectory,
        random_initial_shares=seed_result["random_initial_shares"],
        random_trajectories=random_trajectories,
        sensitivity_uniform_10x=sensitivity.trajectory,
        shifted_payoff_primary=primary.shifted_payoff,
        shifted_payoff_sensitivity_10x=sensitivity.shifted_payoff,
    )
    _write_rows(output_dir / "replicator_metrics.csv", seed_result["rows"])
    manifest = {
        "status": "complete",
        "seed": seed_result["seed"],
        "labels": seed_result["labels"],
        "config": config,
        "random_seed": seed_result["random_seed"],
        "primary_shift_constant": primary.shift_constant,
        "sensitivity_shift_constant": sensitivity.shift_constant,
        "share_invariants_passed": True,
    }
    _write_json(output_dir / "replicator_seed_manifest.json", manifest)
    return manifest


def _review(output_root: pathlib.Path, primary_rows: list[dict],
            sensitivity_rows: list[dict]) -> None:
    lines = [
        "# Formal Replicator Review",
        "",
        "Primary results use uniform initialization and the minimum positive shift rule.",
        "",
        "## Time-Averaged Share by Seed",
        "",
    ]
    for seed in EXPERIMENT_SEEDS:
        lines.append(f"Seed {seed}:")
        rows = [row for row in primary_rows if row["seed"] == seed]
        for rank, row in enumerate(
            sorted(rows, key=lambda item: -item["time_averaged_share"]), start=1
        ):
            extinction = row["time_to_extinction"]
            extinction_text = "never" if extinction in (None, "") else str(extinction)
            lines.append(
                f"- {rank}. {row['entrant']}: average "
                f"{row['time_averaged_share']:.4f}, final "
                f"{row['final_share']:.4f}, extinction {extinction_text}"
            )
        lines.append("")

    sensitivity_by_key = {
        (row["seed"], row["entrant"]): row for row in sensitivity_rows
    }
    changed = []
    for seed in EXPERIMENT_SEEDS:
        rows = [row for row in primary_rows if row["seed"] == seed]
        primary_order = [
            row["entrant"] for row in sorted(
                rows, key=lambda item: -item["time_averaged_share"]
            )
        ]
        sensitivity_order = [
            row["entrant"] for row in sorted(
                (sensitivity_by_key[(seed, row["entrant"])] for row in rows),
                key=lambda item: -item["time_averaged_share"],
            )
        ]
        changed.append(primary_order != sensitivity_order)
    lines.extend([
        "## Shift Sensitivity Boundary",
        "",
        f"- Seeds whose full ranking changes under 10x shift: {sum(changed)} / {len(changed)}",
        "- A changed time average is not a numerical failure: shift changes the discrete-time speed.",
        "- The 10x result is robustness evidence only and never replaces the primary result.",
    ])
    (output_root / "replicator_review.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run(run_id: str, smoke: bool = False) -> dict:
    config = replicator_config(run_id, smoke=smoke)
    tournament_root = pathlib.Path("measurements") / "tournament" / run_id
    if not (tournament_root / "tournament_run_manifest.json").exists():
        raise FileNotFoundError(f"Tournament outputs not found at {tournament_root}")
    output_name = f"{run_id}_smoke" if smoke else run_id
    output_root = pathlib.Path("measurements") / "replicator" / output_name
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "replicator_run_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text("utf-8"))
        if existing.get("config") != config:
            raise RuntimeError("Stored replicator configuration differs from current freeze")
        if existing.get("status") == "complete":
            print(f"Replicator run already complete: {output_root}")
            return existing

    source_hashes = {
        name: _source_hash(name)
        for name in ("leduc_replicator.py", "run_replicator.py")
    }
    manifest = {
        "status": "running",
        "created_at": _now(),
        "config": config,
        "source_hashes": source_hashes,
        "completed_seeds": [],
    }
    _write_json(manifest_path, manifest)

    labels_expected = expected_labels()
    all_rows = []
    for seed in EXPERIMENT_SEEDS:
        matrix_path = tournament_root / f"seed_{seed}" / "payoff_matrix.npz"
        with np.load(matrix_path, allow_pickle=False) as archive:
            matrix = np.asarray(archive["payoff_matrix"], dtype=np.float64)
            labels = archive["labels"].astype(str).tolist()
        if labels != labels_expected:
            raise RuntimeError(f"Replicator entrant labels changed for seed {seed}")
        print(f"Seed {seed}: running {config['steps']} replicator steps", flush=True)
        seed_result = run_seed(matrix, labels, seed, config)
        save_seed_result(seed_result, output_root / f"seed_{seed}", config)
        all_rows.extend(seed_result["rows"])
        manifest["completed_seeds"].append(seed)
        _write_json(manifest_path, manifest)

    _write_rows(output_root / "replicator_metrics_all.csv", all_rows)
    primary_rows = [
        row for row in all_rows
        if row["analysis"] == "primary" and row["initialization"] == "uniform"
    ]
    sensitivity_rows = [
        row for row in all_rows if row["analysis"] == "shift_sensitivity_10x"
    ]
    _write_rows(output_root / "primary_survival_metrics.csv", primary_rows)
    _write_rows(output_root / "shift_sensitivity_metrics.csv", sensitivity_rows)
    _review(output_root, primary_rows, sensitivity_rows)
    manifest.update({
        "status": "complete",
        "completed_at": _now(),
        "completed_seeds": list(EXPERIMENT_SEEDS),
        "primary_metric_rows": len(primary_rows),
        "all_metric_rows": len(all_rows),
    })
    _write_json(manifest_path, manifest)
    print(f"Replicator run complete: {output_root}")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    run(args.run_id, smoke=args.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
