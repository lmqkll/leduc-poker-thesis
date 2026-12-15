"""Independent audit and concise report for a completed formal tournament run."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np

from full_run_launcher import EXPERIMENT_SEEDS, formal_plan
from leduc_core import CONDITIONS
from leduc_tournament import FORMAL_HANDS_PER_PAIRING, pairing_count


def _mean_sd(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def review(run_id: str) -> pathlib.Path:
    root = pathlib.Path("measurements") / "tournament" / run_id
    manifest = json.loads((root / "tournament_run_manifest.json").read_text("utf-8"))
    config = manifest["config"]
    expected_config = {
        "run_id": run_id,
        "evidence_status": "FORMAL",
        "experiment_seeds": list(EXPERIMENT_SEEDS),
        "cfr_iterations": 1_000,
        "hands_per_pairing": FORMAL_HANDS_PER_PAIRING,
    }
    if manifest.get("status") != "complete" or config != expected_config:
        raise RuntimeError("Tournament manifest is not the completed frozen formal run")

    budget_names = [level["name"] for level in formal_plan()["budget_levels"]]
    expected_labels = [
        f"{condition.name}_{budget}"
        for condition in CONDITIONS for budget in budget_names
    ] + ["RandomBot", "CFR"]
    expected_pairs = pairing_count(len(expected_labels))

    ranking_rows = []
    matrix_rows = []
    for seed in EXPERIMENT_SEEDS:
        seed_root = root / f"seed_{seed}"
        with np.load(seed_root / "payoff_matrix.npz", allow_pickle=False) as archive:
            matrix = np.asarray(archive["payoff_matrix"], dtype=np.float64)
            labels = archive["labels"].astype(str).tolist()
        if labels != expected_labels or matrix.shape != (len(labels), len(labels)):
            raise RuntimeError(f"Entrants or matrix shape changed for seed {seed}")
        pairings = list(csv.DictReader(
            (seed_root / "pairings.csv").open(newline="", encoding="utf-8")
        ))
        if len(pairings) != expected_pairs:
            raise RuntimeError(f"Pairing count changed for seed {seed}")
        if {int(row["hands"]) for row in pairings} != {FORMAL_HANDS_PER_PAIRING}:
            raise RuntimeError(f"Formal hand count changed for seed {seed}")
        off_diagonal = matrix + matrix.T
        np.fill_diagonal(off_diagonal, 0.0)
        if not np.array_equal(off_diagonal, np.zeros_like(off_diagonal)):
            raise RuntimeError(f"Off-diagonal antisymmetry failed for seed {seed}")

        row_means = matrix.mean(axis=1)
        row_means_without_diagonal = (
            matrix.sum(axis=1) - np.diag(matrix)
        ) / (len(labels) - 1)
        order = np.argsort(-row_means, kind="stable")
        order_without_diagonal = np.argsort(
            -row_means_without_diagonal, kind="stable"
        )
        ranks_without_diagonal = np.empty(len(labels), dtype=int)
        ranks_without_diagonal[order_without_diagonal] = np.arange(1, len(labels) + 1)
        for rank, index in enumerate(order, start=1):
            ranking_rows.append({
                "seed": seed,
                "rank": rank,
                "entrant": labels[index],
                "mean_pairwise_payoff": float(row_means[index]),
                "rank_excluding_diagonal": int(ranks_without_diagonal[index]),
                "mean_pairwise_payoff_excluding_diagonal": float(
                    row_means_without_diagonal[index]
                ),
                "rank_unchanged_without_diagonal": bool(
                    rank == ranks_without_diagonal[index]
                ),
            })
        matrix_rows.append({
            "seed": seed,
            "diagonal_max_abs": float(np.max(np.abs(np.diag(matrix)))),
            "random_rank": int(np.flatnonzero(order == labels.index("RandomBot"))[0] + 1),
            "cfr_rank": int(np.flatnonzero(order == labels.index("CFR"))[0] + 1),
        })

    cfr = json.loads((root / "cfr" / "cfr_manifest.json").read_text("utf-8"))
    exploitabilities = [row["exploitability"] for row in cfr["exploitability_log"]]
    if not cfr.get("uses_average_policy") or cfr["iterations"] != 1_000:
        raise RuntimeError("CFR benchmark is not the frozen average policy")
    if exploitabilities[-1] >= exploitabilities[0]:
        raise RuntimeError("CFR exploitability did not decrease from first to final log")

    profiles = list(csv.DictReader(
        (root / "c6_profile_summary.csv").open(newline="", encoding="utf-8")
    ))
    expected_profiles = len(CONDITIONS) * len(budget_names) * len(EXPERIMENT_SEEDS)
    if len(profiles) != expected_profiles:
        raise RuntimeError("C6 did not profile every evolved entrant")
    duplicates = list(csv.DictReader(
        (root / "c7_duplicate_summary.csv").open(newline="", encoding="utf-8")
    ))
    if len(duplicates) != len(CONDITIONS) * len(EXPERIMENT_SEEDS):
        raise RuntimeError("C7 did not check every condition and seed")

    ranking_path = root / "head_to_head_rankings.csv"
    with ranking_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ranking_rows[0]))
        writer.writeheader()
        writer.writerows(ranking_rows)

    lines = [
        "# Formal Tournament Review",
        "",
        "This is an integrity and diagnostic report, not a replicator-survival result.",
        "",
        "## Formal Contract",
        "",
        f"- Status: `{manifest['status']}` / `{config['evidence_status']}`",
        f"- Seed count: {len(EXPERIMENT_SEEDS)} (from `EXPERIMENT_SEEDS`)",
        f"- Entrants per seed: {len(expected_labels)} (derived from `CONDITIONS`)",
        f"- Pairings per seed: {expected_pairs} (including diagonal)",
        f"- Hands per pairing: {FORMAL_HANDS_PER_PAIRING}",
        "- Every off-diagonal matrix entry is exactly antisymmetric.",
        "",
        "## CFR Benchmark",
        "",
        "- Policy: OpenSpiel CFR `average_policy()`",
        f"- Iterations: {cfr['iterations']}",
        f"- Exploitability: {exploitabilities[0]:.6f} at the first log -> "
        f"{exploitabilities[-1]:.6f} at the final log",
        "",
        "## Matrix Diagnostics",
        "",
        "| seed | max absolute diagonal | CFR rank | RandomBot rank |",
        "|---:|---:|---:|---:|",
    ]
    for row in matrix_rows:
        lines.append(
            f"| {row['seed']} | {row['diagonal_max_abs']:.4f} | "
            f"{row['cfr_rank']} | {row['random_rank']} |"
        )

    lines.extend([
        "",
        "Diagonal values are measured finite-match estimates, not forced to zero. "
        "No post-hoc failure threshold was introduced.",
        "",
        "## Head-to-Head Ranking",
        "",
        "The displayed primary value includes the measured diagonal because it is "
        "the complete matrix consumed downstream. The exclusion value is retained "
        "as a ranking-robustness check, not as a replacement analysis.",
        "",
    ])
    for seed in EXPERIMENT_SEEDS:
        lines.append(f"Seed {seed}:")
        for row in ranking_rows:
            if row["seed"] == seed:
                lines.append(
                    f"- {row['rank']}. {row['entrant']}: "
                    f"{row['mean_pairwise_payoff']:+.4f} including diagonal; "
                    f"{row['mean_pairwise_payoff_excluding_diagonal']:+.4f} "
                    f"excluding diagonal (rank {row['rank_excluding_diagonal']})"
                )
        lines.append("")

    lines.extend([
        "## C6 Memory-Use Diagnostics",
        "",
        "| condition | cell coverage range | eligible-infoset range |",
        "|---|---:|---:|",
    ])
    for condition in CONDITIONS:
        rows = [row for row in profiles if row["condition"] == condition.name]
        coverage = [float(row["cell_coverage"]) for row in rows]
        eligible = [int(row["eligible_infosets"]) for row in rows if row["eligible_infosets"]]
        eligible_text = "N/A" if not eligible else f"{min(eligible)}-{max(eligible)}"
        lines.append(
            f"| {condition.name} | {min(coverage):.3f}-{max(coverage):.3f} | "
            f"{eligible_text} |"
        )
    lines.extend([
        "",
        "These are actual tournament-distribution profiles. Pilot and untrained "
        "coverage figures are not substituted for them.",
        "",
        "## C7 Paired-Budget Gate",
        "",
        f"- Exact genome duplicates: "
        f"{sum(row['exact_genome_duplicate'] == 'True' for row in duplicates)}",
        f"- Functional duplicates: "
        f"{sum(row['functional_duplicate_status'] == 'duplicate' for row in duplicates)}",
        f"- Distinguishable pairs: "
        f"{sum(row['functional_duplicate_status'] == 'distinguishable' for row in duplicates)}",
        f"- Not measurable: "
        f"{sum(row['functional_duplicate_status'] == 'not_measurable' for row in duplicates)}",
        "",
        "All labels remain in the payoff matrices regardless of C7 status, as frozen.",
        "",
        "## Boundary",
        "",
        "Mean pairwise payoff is not survival. Survival ranking is only produced by "
        "the still-pending per-seed replicator dynamics.",
    ])
    report_path = root / "tournament_review.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    path = review(args.run_id)
    print(f"Tournament review written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
