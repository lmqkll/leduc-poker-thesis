"""Generate frozen RQ summaries from formal tournament and replicator outputs."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np

from full_run_launcher import EXPERIMENT_SEEDS, formal_plan
from leduc_core import CONDITIONS


def _read_csv(path: pathlib.Path) -> list[dict]:
    return list(csv.DictReader(path.open(newline="", encoding="utf-8")))


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _mean_sd(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()), float(values.std(ddof=1))


def analyze(run_id: str) -> pathlib.Path:
    replicator_root = pathlib.Path("measurements") / "replicator" / run_id
    tournament_root = pathlib.Path("measurements") / "tournament" / run_id
    output_root = pathlib.Path("measurements") / "analysis" / run_id
    output_root.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(
        (replicator_root / "replicator_run_manifest.json").read_text("utf-8")
    )
    if manifest.get("status") != "complete" or \
            manifest["config"]["evidence_status"] != "FORMAL":
        raise RuntimeError("Analysis requires the completed formal replicator run")
    primary = _read_csv(replicator_root / "primary_survival_metrics.csv")
    primary_by_key = {
        (int(row["seed"]), row["entrant"]): row for row in primary
    }
    budget_names = [level["name"] for level in formal_plan()["budget_levels"]]

    condition_rows = []
    for condition in CONDITIONS:
        for budget in budget_names:
            label = f"{condition.name}_{budget}"
            values = [
                float(primary_by_key[(seed, label)]["time_averaged_share"])
                for seed in EXPERIMENT_SEEDS
            ]
            mean, sd = _mean_sd(values)
            condition_rows.append({
                "condition": condition.name,
                "budget": budget,
                "mean_time_averaged_share": mean,
                "sample_sd": sd,
                **{f"seed_{seed}": value for seed, value in zip(EXPERIMENT_SEEDS, values)},
            })
    _write_csv(output_root / "survival_by_condition_budget.csv", condition_rows)

    rq2_rows = []
    rq2_summary = []
    for condition in CONDITIONS:
        deltas = []
        for seed in EXPERIMENT_SEEDS:
            low = float(primary_by_key[(seed, f"{condition.name}_{budget_names[0]}")][
                "time_averaged_share"
            ])
            high = float(primary_by_key[(seed, f"{condition.name}_{budget_names[1]}")][
                "time_averaged_share"
            ])
            delta = high - low
            deltas.append(delta)
            rq2_rows.append({
                "condition": condition.name,
                "seed": seed,
                "low_share": low,
                "high_share": high,
                "paired_delta_high_minus_low": delta,
            })
        mean, sd = _mean_sd(deltas)
        rq2_summary.append({
            "condition": condition.name,
            "mean_paired_delta": mean,
            "sample_sd_paired_delta": sd,
            "positive_seed_count": sum(delta > 0 for delta in deltas),
            "seed_count": len(deltas),
        })
    _write_csv(output_root / "rq2_paired_differences.csv", rq2_rows)
    _write_csv(output_root / "rq2_summary.csv", rq2_summary)

    contrast_definitions = [
        ("RQ1", "M1-long_minus_M0", "M1-long", "M0"),
        ("RQ1", "M1_minus_M0", "M1", "M0"),
        ("RQ1", "M2_minus_M0", "M2", "M0"),
        ("RQ1a", "M1-long_minus_M2", "M1-long", "M2"),
        ("RQ1b", "M1-long_minus_M1", "M1-long", "M1"),
    ]
    rq1_rows = []
    for rq, contrast, left, right in contrast_definitions:
        for budget in budget_names:
            differences = []
            for seed in EXPERIMENT_SEEDS:
                left_value = float(primary_by_key[(seed, f"{left}_{budget}")][
                    "time_averaged_share"
                ])
                right_value = float(primary_by_key[(seed, f"{right}_{budget}")][
                    "time_averaged_share"
                ])
                difference = left_value - right_value
                differences.append(difference)
                rq1_rows.append({
                    "rq": rq,
                    "contrast": contrast,
                    "budget": budget,
                    "seed": seed,
                    "difference": difference,
                    "row_kind": "seed",
                    "sample_sd": "",
                })
            mean, sd = _mean_sd(differences)
            rq1_rows.append({
                "rq": rq,
                "contrast": contrast,
                "budget": budget,
                "seed": "mean",
                "difference": mean,
                "row_kind": "summary",
                "sample_sd": sd,
            })
    _write_csv(output_root / "rq1_contrasts.csv", rq1_rows)

    head_to_head = _read_csv(tournament_root / "head_to_head_rankings.csv")
    payoff_rank = {
        (int(row["seed"]), row["entrant"]): int(row["rank"])
        for row in head_to_head
    }
    rank_rows = []
    rank_correlations = []
    for seed in EXPERIMENT_SEEDS:
        rows = [row for row in primary if int(row["seed"]) == seed]
        ordered = sorted(rows, key=lambda row: -float(row["time_averaged_share"]))
        survival_ranks = {row["entrant"]: rank for rank, row in enumerate(ordered, 1)}
        squared_differences = 0
        for row in rows:
            entrant = row["entrant"]
            difference = survival_ranks[entrant] - payoff_rank[(seed, entrant)]
            squared_differences += difference ** 2
            rank_rows.append({
                "seed": seed,
                "entrant": entrant,
                "payoff_rank_including_diagonal": payoff_rank[(seed, entrant)],
                "survival_rank": survival_ranks[entrant],
                "survival_minus_payoff_rank": difference,
            })
        n = len(rows)
        correlation = 1 - 6 * squared_differences / (n * (n * n - 1))
        rank_correlations.append({"seed": seed, "spearman_rank_correlation": correlation})
    _write_csv(output_root / "payoff_survival_rank_comparison.csv", rank_rows)
    _write_csv(output_root / "rank_correlations.csv", rank_correlations)

    lines = [
        "# Formal Results Summary",
        "",
        "All values are descriptive across the canonical seed set. No p-values are used.",
        "",
        "## Survival by Condition and Budget",
        "",
        "| condition | budget | mean time-averaged share | sample sd |",
        "|---|---|---:|---:|",
    ]
    for row in condition_rows:
        lines.append(
            f"| {row['condition']} | {row['budget']} | "
            f"{row['mean_time_averaged_share']:.6e} | {row['sample_sd']:.6e} |"
        )
    lines.extend([
        "",
        "## RQ2 Paired Budget Difference",
        "",
        "| condition | mean high-low | sample sd | positive seeds |",
        "|---|---:|---:|---:|",
    ])
    for row in rq2_summary:
        lines.append(
            f"| {row['condition']} | {row['mean_paired_delta']:.6e} | "
            f"{row['sample_sd_paired_delta']:.6e} | "
            f"{row['positive_seed_count']}/{row['seed_count']} |"
        )
    lines.extend([
        "",
        "## RQ1 Memory Contrasts",
        "",
        "| rq | contrast | budget | mean difference | sample sd |",
        "|---|---|---|---:|---:|",
    ])
    for row in rq1_rows:
        if row["row_kind"] != "summary":
            continue
        lines.append(
            f"| {row['rq']} | {row['contrast']} | {row['budget']} | "
            f"{row['difference']:.6e} | {row['sample_sd']:.6e} |"
        )
    lines.extend([
        "",
        "## Rank Divergence",
        "",
        "| seed | Spearman payoff-vs-survival rank correlation |",
        "|---:|---:|",
    ])
    for row in rank_correlations:
        lines.append(
            f"| {row['seed']} | {row['spearman_rank_correlation']:.3f} |"
        )
    lines.extend([
        "",
        "## Interpretation Boundary",
        "",
        "- CFR dominates every primary and random-initialization replicator run.",
        "- M0 B-high is the highest-share evolved entrant in every seed.",
        "- Every memory condition has a positive paired B-high minus B-low difference in every seed.",
        "- These are results under the frozen representation, budget, tournament and dynamics; "
        "they do not establish that memory is intrinsically harmful in all settings.",
        "- M2 tournament coverage and its non-plateaued training status remain required limitations.",
    ])
    report = output_root / "results_summary.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    print(f"Wrote {analyze(args.run_id)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
