"""Read-only exact replay and metric audit for the formal replicator run."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time

import numpy as np

from full_run_launcher import EXPERIMENT_SEEDS
from run_replicator import run_seed


def validate(run_id: str) -> dict:
    started = time.perf_counter()
    tournament_root = pathlib.Path("measurements") / "tournament" / run_id
    root = pathlib.Path("measurements") / "replicator" / run_id
    manifest = json.loads((root / "replicator_run_manifest.json").read_text("utf-8"))
    if manifest.get("status") != "complete" or \
            manifest.get("config", {}).get("evidence_status") != "FORMAL":
        raise RuntimeError("Replicator run is not completed formal evidence")
    config = manifest["config"]
    stored_metrics = list(csv.DictReader(
        (root / "replicator_metrics_all.csv").open(newline="", encoding="utf-8")
    ))

    replay_rows = []
    random_winners = []
    maximum_metric_error = 0.0
    for seed in EXPERIMENT_SEEDS:
        with np.load(
            tournament_root / f"seed_{seed}" / "payoff_matrix.npz",
            allow_pickle=False,
        ) as archive:
            matrix = np.asarray(archive["payoff_matrix"], dtype=np.float64)
            labels = archive["labels"].astype(str).tolist()
        replay = run_seed(matrix, labels, seed, config)
        with np.load(
            root / f"seed_{seed}" / "replicator_trajectories.npz",
            allow_pickle=False,
        ) as archive:
            stored = {name: archive[name] for name in archive.files}

        comparisons = {
            "primary_trajectory_exact": np.array_equal(
                replay["primary"].trajectory, stored["primary_uniform"]
            ),
            "random_initial_shares_exact": np.array_equal(
                replay["random_initial_shares"], stored["random_initial_shares"]
            ),
            "random_trajectories_exact": np.array_equal(
                np.stack([result.trajectory for result in replay["random_results"]]),
                stored["random_trajectories"],
            ),
            "sensitivity_trajectory_exact": np.array_equal(
                replay["sensitivity"].trajectory,
                stored["sensitivity_uniform_10x"],
            ),
        }
        if not all(comparisons.values()):
            raise RuntimeError(f"Replicator exact replay failed for seed {seed}: {comparisons}")

        seed_metrics = [row for row in stored_metrics if int(row["seed"]) == seed]
        stored_by_key = {
            (
                row["analysis"], row["initialization"], row["initialization_index"],
                row["entrant"],
            ): row
            for row in seed_metrics
        }
        for row in replay["rows"]:
            key = (
                row["analysis"], row["initialization"],
                "" if row["initialization_index"] is None else str(row["initialization_index"]),
                row["entrant"],
            )
            stored_row = stored_by_key[key]
            for field in ("time_averaged_share", "final_share", "shift_constant"):
                error = abs(float(stored_row[field]) - float(row[field]))
                maximum_metric_error = max(maximum_metric_error, error)
                if error > 1e-15:
                    raise RuntimeError(f"Metric drift exceeds tolerance for {key}, {field}")
            expected_extinction = "" if row["time_to_extinction"] is None \
                else str(row["time_to_extinction"])
            if stored_row["time_to_extinction"] != expected_extinction:
                raise RuntimeError(f"Extinction mismatch for {key}")

        for index, result in enumerate(replay["random_results"]):
            winner = labels[int(np.argmax(result.time_averaged_share))]
            random_winners.append({"seed": int(seed), "initialization": index, "winner": winner})

        replay_rows.append({"seed": int(seed), **{key: bool(value) for key, value in comparisons.items()}})

    report = {
        "status": "pass",
        "run_id": run_id,
        "scope": "READ-ONLY VALIDATION - FORMAL OUTPUTS UNCHANGED",
        "exact_replay": replay_rows,
        "maximum_metric_absolute_error": maximum_metric_error,
        "random_initialization_winners": random_winners,
        "all_random_initialization_winners_are_cfr": all(
            row["winner"] == "CFR" for row in random_winners
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (root / "additional_validation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    lines = [
        "# Additional Formal Replicator Validation",
        "",
        "Read-only exact replay. Formal trajectories and metrics are unchanged.",
        "",
        "| seed | primary | random starts | random trajectories | 10x sensitivity |",
        "|---:|---|---|---|---|",
    ]
    for row in replay_rows:
        lines.append(
            f"| {row['seed']} | {row['primary_trajectory_exact']} | "
            f"{row['random_initial_shares_exact']} | "
            f"{row['random_trajectories_exact']} | "
            f"{row['sensitivity_trajectory_exact']} |"
        )
    lines.extend([
        "",
        f"- Maximum metric reconstruction error: {maximum_metric_error:.3e}",
        f"- CFR wins all random-initialization runs: "
        f"{report['all_random_initialization_winners_are_cfr']}",
        "- Share non-negativity and unit-sum checks are also asserted by the formal runner.",
    ])
    (root / "additional_validation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    report = validate(args.run_id)
    print(
        f"Formal replicator validation passed in {report['elapsed_seconds']:.2f}s: "
        f"measurements/replicator/{args.run_id}/additional_validation.md"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
